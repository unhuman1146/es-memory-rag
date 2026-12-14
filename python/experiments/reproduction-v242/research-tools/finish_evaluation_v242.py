"""Finish the current frozen experiment in order, failing closed on any check."""
from pathlib import Path
from datetime import datetime,timezone
import subprocess,sys,time,json
root=Path('D:/moyuan-next-20261116');source=root/'moyuan-2.4.2';run=root/'runs/v242';out=run/'evaluation'
runtime=root/'runtime/Scripts/python.exe'
def phase(name,**extra):
    data={'phase':name,'utc':datetime.now(timezone.utc).isoformat(),**extra}
    (run/'completion-phase.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8');print(data,flush=True)
def command(name,args,log):
    phase(name)
    with (run/log).open('w',encoding='utf-8') as stream:subprocess.run([str(a) for a in args],cwd=source,stdout=stream,stderr=subprocess.STDOUT,check=True)
try:
    if (run/'completion-phase.json').exists():raise ValueError('completion coordinator already exists')
    phase('waiting_for_all_frozen_predictions')
    deadline=time.monotonic()+5400
    while not (out/'predictions-complete.json').exists():
        if time.monotonic()>deadline:raise TimeoutError('prediction completion not observed within 90 minutes')
        time.sleep(10)
    time.sleep(5)
    command('validating_before_label_opening',[sys.executable,root/'tools/validate_v242_predictions.py'],'preopen.log')
    command('scoring_after_all_predictions_verified',[runtime,'tools/evaluate_experts.py','--root',root,'--stage','score'],'score.log')
    command('independent_metric_and_scope_verification',[sys.executable,'tools/verify_experts.py','--root',root],'independent.log')
    command('external_regression_dependence_audit',[sys.executable,root/'tools/audit_external_dependence_v242.py'],'external-audit.log')
    command('actual_online_test_latency',[runtime,'tools/time_experts.py','--root',root,'--phase','test','--queries','48'],'time-test.log')
    phase('evaluation_complete')
except Exception as exc:
    phase('failed',error=repr(exc));raise
