"""One-command full rerun in a fresh folder, preserving the supplied results."""
from pathlib import Path
import argparse, json, os, shutil, subprocess, sys, time
import importlib.metadata
import platform

def environment_metadata():
    packages=['numpy','pandas','scipy','scikit-learn','torch','matplotlib','joblib','threadpoolctl','reportlab','PyMuPDF','Pillow']
    return {'python':platform.python_version(),'platform':platform.platform(),'machine':platform.machine(),
            'logical_cpus':os.cpu_count(),'model_device':'cpu','model_threads':3,
            'packages':{p:importlib.metadata.version(p) for p in packages}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',default='data')
    p.add_argument('--run-dir',default='reproduced_run')
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    data=Path(a.data_dir).resolve();dest=Path(a.run_dir).resolve()
    for name in ['eventflow_train.csv','eventflow_test.csv','eventflow_test_labels.csv']:
        if not (data/name).is_file():raise FileNotFoundError(data/name)
    if dest.exists():raise FileExistsError('Choose a new --run-dir to preserve existing results: '+str(dest))
    dest.mkdir(parents=True);(dest/'data').mkdir()
    (dest/'results').mkdir()
    (dest/'results/environment.json').write_text(json.dumps(environment_metadata(),indent=2))
    if (root/'config').exists():shutil.copytree(root/'config',dest/'config')
    env=dict(os.environ,OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='3',MKL_NUM_THREADS='3',
             PYTHONPATH=str(root)+os.pathsep+os.environ.get('PYTHONPATH',''))
    commands=[
        [sys.executable,str(root/'src/prepare.py'),'--data-dir',str(data)],
        [sys.executable,str(root/'src/classical.py')],
        [sys.executable,str(root/'src/deep.py')],
        [sys.executable,str(root/'src/context_analysis.py')],
        [sys.executable,'-m','src.generation'],
        [sys.executable,str(root/'src/finalize.py'),'--data-dir',str(data)],
        [sys.executable,str(root/'src/analyze.py')],
        [sys.executable,str(root/'src/report.py')],
    ]
    log=[]
    for command in commands:
        print('Running:', ' '.join(command),flush=True);t=time.perf_counter()
        result=subprocess.run(command,cwd=dest,env=env)
        log.append({'command':command,'seconds':time.perf_counter()-t,'returncode':result.returncode})
        (dest/'run_log.json').write_text(json.dumps(log,indent=2))
        result.check_returncode()
    print('Full rerun saved in',dest,flush=True)

if __name__=='__main__':main()
