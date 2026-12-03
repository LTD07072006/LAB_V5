"""Stream Kaggle OOF progress, finite losses, and errors to a local log."""
import argparse
import sys
import time
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi


def main():
    ap=argparse.ArgumentParser();ap.add_argument('kernel');ap.add_argument('--log',type=Path,required=True);args=ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    args.log.parent.mkdir(parents=True,exist_ok=True)
    api=KaggleApi();api.authenticate()
    seen=set();last_status=None
    with args.log.open('a',encoding='utf-8') as output:
        while True:
            try:
                info=api.kernels_status(args.kernel); status=str(info.status)
                if status!=last_status:
                    msg=f'kernel_status={status} failure={info.failure_message or ""}'
                    print(msg,flush=True);output.write(msg+'\n');output.flush();last_status=status
                if any(x in status.upper() for x in ('ERROR','CANCEL','COMPLETE')):
                    break
                if 'QUEUED' in status.upper():time.sleep(15);continue
                for event in api.kernels_logs_stream(args.kernel):
                    text=event.get('data','')
                    if not text:continue
                    for line in text.replace('\r','\n').splitlines():
                        if line not in seen and any(s in line.lower() for s in ('"event"','traceback','runtimeerror','exception','0 corrupt','error:')):
                            seen.add(line);output.write(line+'\n');output.flush();print(line[-1000:],flush=True)
            except Exception as exc:
                print(f'log/status retry: {type(exc).__name__}: {exc}',flush=True)
            time.sleep(15)


if __name__=='__main__':main()
