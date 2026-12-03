"""Pair features and decision rules for the frozen V4 candidate pool."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.stats import beta
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'kaggle_outputs/fire_oof_selector_full/oof_selector_results'
SCENES = ROOT / 'kaggle_oof_selector_assets/oof_scene_split.json'
DATA = ROOT / 'DDAF_Reproduction/work/data'
FROZEN = ROOT / 'output/v4_resolution_tile_ablation/hybrid_progress.jsonl'
OUT = ROOT / 'output/v4_research_rescue'
FAMILIES = ('full', 'flip', 'tile', 'context')
SEED = 20261119
RADIUS = 100.


def load_rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


@dataclass(frozen=True)
class Detection:
    point: tuple[float, float]
    box: tuple[float, float, float, float]
    confidence: float
    keypoint_confidence: float
    source: str

    @classmethod
    def from_record(cls, d, source=None):
        if not d or d.get('point') is None:
            return None
        point, box = tuple(d['point']), tuple(d['box'])
        if len(point)!=2 or len(box)!=4 or not all(math.isfinite(v) for v in (*point, *box)) or area(box)<=0:
            return None
        return cls(point, box, float(d['conf']), float(d.get('kp_conf', d.get('kp', 0.))), source or d['source'])


def family(d):
    return next((f for f in FAMILIES if d.source.startswith(f)), 'context')


def area(box):
    return max(0., box[2]-box[0])*max(0., box[3]-box[1])


def iou(a, b):
    overlap = area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))
    return overlap/max(1e-9, area(a)+area(b)-overlap)


def prepared_candidates(raw):
    return tuple(c for d in raw if (c := Detection.from_record(d)) is not None)


def oof_base(candidates):
    return max((c for c in candidates if c.source=='full' and c.confidence>=.25),
               key=lambda c: (area(c.box), c.confidence), default=None)


def valid_in_image(d, width, height):
    return d is not None and 0<=d.point[0]<width and 0<=d.point[1]<height


def tile_edge(d, width, height):
    if d.source not in ('tile0', 'tile1', 'tile2', 'tile3'):
        return 1.
    tw, th = min(width, math.ceil(width/1.75)), min(height, math.ceil(height/1.75))
    ty, tx = divmod(int(d.source[-1]), 2)
    x, y = tx*(width-tw), ty*(height-th)
    bx, by, br, bb = d.box
    gap = min(d.point[0]-x, d.point[1]-y, x+tw-d.point[0], y+th-d.point[1], bx-x, by-y, x+tw-br, y+th-bb)
    return max(0., gap)/max(1., min(tw, th))


def crop_box(image, box):
    height, width = image.shape[:2]
    x, y, r, b = box
    x, y = max(0, min(width-1, math.floor(x))), max(0, min(height-1, math.floor(y)))
    r, b = min(width, max(x+1, math.ceil(r))), min(height, max(y+1, math.ceil(b)))
    return image[y:b, x:r]


def appearance(image, box):
    sample = cv2.resize(crop_box(image, box), (40, 40), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    h,s,v = cv2.split(hsv)
    warm = ((h<35)|(h>170))&(s>50)&(v>105)
    glare = (s<55)&(v>210)
    parts = ((warm, glare, s, v), (warm[:20], glare[:20], s[:20], v[:20]),
             (warm[20:], glare[20:], s[20:], v[20:]))
    features = [x for w,g,sat,val in parts for x in (
        w.mean(), g.mean(), sat.mean()/255., val.mean()/255., val.std()/255.)]
    features.extend([float((v>245).mean()), cv2.Laplacian(gray, cv2.CV_32F).var()/65025.])
    return np.asarray(features, dtype=np.float32)


def descriptor(d, observations, width, height):
    x,y,r,b = d.box
    bw,bh = max(1.,r-x),max(1.,b-y)
    px,py = d.point
    others = [c for c in observations if c.source!=d.source and
              math.dist(c.point,d.point)<=max(15., .15*math.hypot(bw,bh)) and iou(c.box,d.box)>=.25]
    support = [len({c.source for c in others if family(c)==f}) for f in FAMILIES]
    return np.asarray([d.confidence,d.keypoint_confidence,d.keypoint_confidence-d.confidence,
                       math.log(bw*bh/(width*height)), math.log(bw/bh), px/width,py/height,
                       (px-x)/bw,(py-y)/bh,(b-py)/bh, float(min(x,y,width-r,height-b)<8),
                       tile_edge(d,width,height), *[float(family(d)==f) for f in FAMILIES], *support], dtype=np.float32)


def region_context(image, d):
    x,y,r,b = d.box
    px,py = d.point
    margin_x, margin_y = max(12., .40*(r-x)), max(12., .40*(b-y))
    side = max(12., min(90., .28*max(r-x,b-y)))
    return np.r_[appearance(image, (x,y,r,b)),
                 appearance(image, (x-margin_x,y-margin_y,r+margin_x,b+margin_y)),
                 appearance(image, (px-side,py-side,px+side,py+side))]


@dataclass
class ImagePairs:
    base: Detection | None
    options: tuple[Detection, ...]
    raw: tuple[Detection, ...]
    geometry: np.ndarray | None
    visual: np.ndarray | None
    hard_mask: np.ndarray
    corridor_penalty: np.ndarray
    elapsed_ms: float = 0.


def pair_features(image, base, raw):
    """Compute candidate features from pixels and predictions only."""
    start = perf_counter()
    height,width = image.shape[:2]
    options = tuple(c for c in raw if valid_in_image(c,width,height) and base and base.point!=c.point
                    and math.dist(base.point,c.point)>=3.)
    if not options:
        return ImagePairs(base, options, raw, None, None, np.empty(0,dtype=bool), np.empty(0),
                          1000*(perf_counter()-start))
    geometry, visual, masks, penalties = [], [], [], []
    reference = descriptor(base,raw,width,height)
    ref_visual = region_context(image,base)
    global_visual = appearance(image,(0,0,width,height))
    rx,ry,rr,rb = base.box
    rh = max(1.,rb-ry)
    for c in options:
        f = descriptor(c,raw,width,height)
        overlap = iou(base.box,c.box)
        dx,dy = c.point[0]-base.point[0],c.point[1]-base.point[1]
        d = math.hypot(dx,dy)
        geometry.append(np.r_[reference,f,f-reference,overlap,d, dx/width,dy/height])
        alternate = region_context(image,c)
        visual.append(np.r_[ref_visual,alternate,alternate-ref_visual,global_visual])
        offset = (c.point[1]-rb)/rh
        # A geometric preference, not a physical GT rule. Independent boxes retain their own hypotheses.
        local = overlap>=.25
        masks.append(not local or -.40<=offset<=.10)
        penalties.append(min(1.,max(0.,-.40-offset,offset-.10)) if local else .25)
    return ImagePairs(base,options,raw,np.asarray(geometry,dtype=np.float32),np.asarray(visual,dtype=np.float32),
                      np.asarray(masks),np.asarray(penalties),1000*(perf_counter()-start))


def matrix(pairs, mode):
    return (np.column_stack((pairs.geometry,pairs.visual)) if mode=='context' else pairs.geometry)


def probability_logit(probability):
    p = np.clip(probability, 1e-5, 1-1e-5)
    return np.log(p/(1-p)).reshape(-1,1)


def fit_estimators(training, mode):
    xs, gains, damage, correct, point_weights, correct_weights = [], [], [], [], [], []
    for pairs, label, raw_iou in training:
        if not pairs.options:
            continue
        gt, source = label
        weights = {'manual':1.,'sam3':.7,'yolo_fallback':.35}
        weight = (weights.get(source,.7) if gt is not None else 1.)/len(pairs.options)
        before = math.dist(gt,pairs.base.point) if gt is not None else math.nan
        for feature,candidate in zip(matrix(pairs,mode),pairs.options,strict=True):
            after = math.dist(gt,candidate.point) if gt is not None else math.nan
            xs.append(feature)
            gains.append(np.clip(before-after,-600.,600.))
            damage.append(before<=RADIUS<after)
            assigned_iou = raw_iou.get(candidate,0.)
            correct.append(gt is not None and after<=RADIUS and assigned_iou>=.25)
            point_weights.append(weight*(2. if before<=RADIUS<after else 1.))
            hard_negative = not correct[-1] and candidate.confidence>=.55
            correct_weights.append(weight*(2. if hard_negative else 1.))
    x,y = np.asarray(xs),np.asarray(gains)
    positive = np.isfinite(y)
    params = dict(max_iter=115,max_leaf_nodes=11,min_samples_leaf=28,learning_rate=.055,
                  l2_regularization=5.,early_stopping=False,random_state=SEED)
    models = {'mode':mode,
              'gain':HistGradientBoostingRegressor(**params).fit(x[positive],y[positive],sample_weight=np.asarray(point_weights)[positive]),
              'damage':HistGradientBoostingClassifier(**params).fit(x[positive],np.asarray(damage)[positive],sample_weight=np.asarray(point_weights)[positive]),
              'correct':HistGradientBoostingClassifier(**params).fit(x,correct,sample_weight=correct_weights)}
    return models,{'images':len(training),'pairs':len(x),'point_pairs':int(positive.sum()),
                   'damage_pairs':sum(damage),'correct_region_pairs':sum(correct)}


def score(pairs, model, calibrated=True):
    if not pairs.options:
        return np.empty(0),np.empty(0),np.empty(0)
    x = matrix(pairs,model['mode'])
    gain = model['gain'].predict(x)
    outputs = []
    for key in ('damage','correct'):
        probs = model[key].predict_proba(x)[:,1]
        if calibrated:
            probs = model[f'{key}_platt'].predict_proba(probability_logit(probs))[:,1]
        outputs.append(probs)
    return gain,*outputs


def calibration_data(examples, model):
    accum = {k:([],[],[]) for k in ('damage','correct')}
    for pairs, (gt,_), box_iou in examples:
        _,damage,correct = score(pairs,model,False)
        if not pairs.options:
            continue
        before = math.dist(gt,pairs.base.point) if gt is not None else math.inf
        for i,c in enumerate(pairs.options):
            after = math.dist(gt,c.point) if gt is not None else math.inf
            for key,probability,label in (('damage',damage[i],before<=RADIUS<after),
                                          ('correct',correct[i],after<=RADIUS and box_iou.get(c,0.)>=.25)):
                if key=='damage' and gt is None:
                    continue
                pred,target,weights = accum[key]
                pred.append(probability)
                target.append(int(label))
                weights.append(1./len(pairs.options))
    return {k:tuple(np.asarray(v) for v in data) for k,data in accum.items()}


def fit_calibration(model, examples):
    event_counts = {}
    for key,(p,y,w) in calibration_data(examples,model).items():
        if len(np.unique(y))!=2:
            raise ValueError(f'Calibrator for {key} requires both classes')
        model[f'{key}_platt'] = LogisticRegression(C=100.,max_iter=500).fit(probability_logit(p),y,sample_weight=w)
        event_counts[key] = {'pairs':len(y),'events':int(y.sum())}
    return event_counts


def calibration_report(examples, model):
    result = {}
    for key,(raw,y,w) in calibration_data(examples,model).items():
        calibrated = model[f'{key}_platt'].predict_proba(probability_logit(raw))[:,1]
        bins = np.linspace(0.,1.,11)
        reliability = []
        for lo,hi in zip(bins[:-1],bins[1:],strict=True):
            mask = (calibrated>=lo)&((calibrated<=hi) if hi==1. else (calibrated<hi))
            reliability.append({'lo':lo,'hi':hi,'pairs':int(mask.sum()),
                                'predicted':float(np.average(calibrated[mask],weights=w[mask])) if mask.any() else None,
                                'observed':float(np.average(y[mask],weights=w[mask])) if mask.any() else None})
        result[key] = {'pairs':len(y),'events':int(y.sum()),'raw_brier':float(brier_score_loss(y,raw,sample_weight=w)),
                       'platt_brier':float(brier_score_loss(y,calibrated,sample_weight=w)), 'bins':reliability}
    return result


def select_index(pairs, scores, policy):
    """Return an option index or None to retain V4. No image ID or GT input."""
    if policy is None or not pairs.options:
        return None
    gain,damage,correct = scores
    adjusted = gain-policy['penalty_px']*pairs.corridor_penalty
    feasible = (adjusted>=policy['gain'])&(damage<=policy['damage'])&(correct>=policy['correct'])
    if policy['hard']:
        feasible &= pairs.hard_mask
    allowed = np.flatnonzero(feasible)
    return max(allowed.tolist(),key=lambda i:(adjusted[i],-damage[i],correct[i])) if len(allowed) else None


def metric_values(before, after, changed):
    positive = [i for i,e in enumerate(before) if e is not None]
    finite = [after[i] for i in positive if math.isfinite(after[i])]
    missed = len(positive)-len(finite)
    return {'positive':len(positive),'scored':len(finite),'missing':missed,
            'mean_px':float(np.mean(finite)) if finite else None,'median_px':float(np.median(finite)) if finite else None,
            'pck25':sum(after[i]<=25 for i in positive),'pck50':sum(after[i]<=50 for i in positive),
            'over100':sum(e>RADIUS for e in finite),'rescued100':sum(RADIUS<before[i]<math.inf and after[i]<=RADIUS for i in positive),
            'new100':sum(before[i]<=RADIUS<after[i]<math.inf for i in positive),'switches':sum(changed)}


def point_error(point, gt):
    return math.dist(point,gt) if gt is not None and point is not None else (math.inf if gt is not None else None)


def lock_policy(examples, predictions, groups, corridor, alpha=.05):
    before = [point_error(p.base.point if p.base else None,gt) for p,(gt,_),_ in examples]
    candidates = [[point_error(c.point,gt) for c in p.options] for p,(gt,_),_ in examples]
    baseline = metric_values(before,before,[False]*len(before))
    group_count = len(set(groups))
    thresholds = list(product((0.,10.,25.,50.,90.,140.),(.005,.015,.035,.075,.15),(.40,.60,.75,.90)))
    grid = []
    for gain,damage,correct in thresholds:
        policy = {'gain':gain,'damage':damage,'correct':correct,'hard':corridor=='hard',
                  'penalty_px':35. if corridor=='soft' else 0.}
        chosen = [select_index(item[0],score_row,policy) for item,score_row in zip(examples,predictions,strict=True)]
        selected = [candidates[i][pick] if pick is not None else before[i] for i,pick in enumerate(chosen)]
        m = metric_values(before,selected,[v is not None for v in chosen])
        harmed = len({groups[i] for i,e in enumerate(before) if e is not None and e<=RADIUS<selected[i]<math.inf})
        fixed_upper = beta.ppf(1-alpha/len(thresholds),harmed+1,group_count-harmed) if harmed<group_count else 1.
        eligible = (m['new100']==0 and m['over100']<baseline['over100'] and m['mean_px']<baseline['mean_px']
                    and m['pck25']>=baseline['pck25'] and m['pck50']>=baseline['pck50'])
        grid.append({'policy':policy,'metrics':m,'scene_groups_with_damage':harmed,
                     'simultaneous_group_damage_upper95':float(fixed_upper),'eligible':eligible})
    locked = min((t for t in grid if t['eligible']),
                 key=lambda t:(-t['metrics']['rescued100'],t['metrics']['mean_px'],t['policy']['damage']),default=None)
    return {'policy':locked['policy'] if locked else None,'selected':locked,'baseline':baseline,
            'group_count':group_count,'grid':grid}
