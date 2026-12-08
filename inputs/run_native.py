from pathlib import Path
import argparse, subprocess, os, json
p=argparse.ArgumentParser();p.add_argument('stage',choices=['placement','routing']);p.add_argument('--kernel-root',type=Path,default=Path('/content/PANDA/pr_kernel'));p.add_argument('--generic',action='store_true');a=p.parse_args()
r=Path(__file__).resolve().parent; out=r/(a.stage+'_result');out.mkdir(exist_ok=True)
flags={'techfile':r/'lef.json','paramfile':r/'allconfig.json','netlist':r/('topology_generic.sp' if a.generic else 'topology_clean.sp'),'pcelldir':r/('generic_pcells' if a.generic else 'pcells'),'stdcell':r/('stdcell_generic.json' if a.generic else 'stdcell.json'),'result':out,'sym':r/'symmetry.json','placepr':r/'placepr.json','multi_sym':r/'multi_symmetric_group.json'}
if a.generic: raise SystemExit('Generic alternative requires its own validated instance-name symmetry constraints; do not run silently.')
if a.stage=='routing':
 db=r/'placement_result/db_size_information.json'
 if not db.is_file():raise SystemExit('Missing real placement db_size_information.json')
 flags.update(symmetric_net=r/'symmetric_net.json',virtuoso_workdir='',virtuoso_replay_file='',netlist_old=flags['netlist'],db_size_json=db,technology_node='T65',result_gds=out/'double_tail_native.gds',pcelloutlib='double_tail_n65',skill_position=r/'pcell_skill')
cmd=[str(a.kernel_root/a.stage)]+['--'+k+'='+str(v) for k,v in flags.items()]
print('Launching original native kernel:',cmd,flush=True)
log=r/('run_'+a.stage+'.log')
with log.open('w') as f:q=subprocess.run(cmd,cwd=r,stdout=f,stderr=subprocess.STDOUT)
print(log.read_text()[-16000:]);print('exit_code=',q.returncode,flush=True)
if q.returncode:raise SystemExit(q.returncode)
if 'Pin Shape' in log.read_text() and 'is empty' in log.read_text():raise SystemExit('Native parser reported empty pin shape')
print('Native process returned zero; inspect artifacts and qualify output independently.')
