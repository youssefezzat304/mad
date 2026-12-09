"""Regenerate compact reference fixtures and export checkpoint parity inputs.

Uses the original source only in an isolated temporary directory. Generated
weights and full model inputs remain under ignored artifacts/parity.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

REFERENCE_COMMIT = "aa4ee5579dcdbddc5af7743043a784d11805a578"

WORKER = r'''
import json, numpy as np, pandas as pd, torch
from pathlib import Path
from sleepwalker.models.MAD import MAD, prepare_mad_events, prepare_mad_target, prepare_mad_recording, stitch_mad_predictions, score_mad_recording, select_mad_thresholds
from sleepwalker.trainer.utils.disk import load_checkpoint
root=Path(OUTPUT)
torch.set_num_threads(1)
torch.manual_seed(17)
trainer,model=load_checkpoint(CHECKPOINT,map_location='cpu')
model.eval()
torch.save(model.state_dict(),root/'weights.pt')
x=torch.randn(2,38400,4)
with torch.inference_mode(): out=model(x)
np.savez(root/'model.npz',x=x.numpy(),**{k:v.numpy() for k,v in out.items()})
times=pd.date_range('2024-01-01',periods=300,freq='1s')
labels=pd.DataFrame({'arousal':(np.arange(300)%17<4).astype(int),'wake':(np.arange(300)%100<30).astype(int),'n1':(np.arange(300)%41<8).astype(int)},index=times)
labels.to_pickle(root/'labels.pkl')
np.savez(root/'targets.npz',**{k:v.numpy() for k,v in prepare_mad_target(labels,labels).items()})
events=pd.DataFrame({'Label':['n2','arousal','arousal','n1'],'Starttime':pd.to_datetime(['2024-01-01','2024-01-01 00:01:20','2024-01-01 00:02:30.2','2024-01-01 00:03:00'],format='mixed'),'Endtime':pd.to_datetime(['2024-01-01 00:05:00','2024-01-01 00:01:23.4','2024-01-01 00:02:34','2024-01-01 00:03:30'],format='mixed')})
events.to_pickle(root/'events.pkl');prepare_mad_events(events)[0].to_pickle(root/'prepared_events.pkl')
rng=np.random.default_rng(42)
channels={k:(rng.normal(size=(4096,1)),'uV') for k in ('eeg','eog_right','eog_left','emg','ecg')}
np.savez(root/'channels.npz',**{k:v[0] for k,v in channels.items()})
np.savez(root/'prepared.npz',**{k:v[0] for k,v in prepare_mad_recording(channels).items()})
frames=[]
for task in ('arousal','wake'):
 frames.append(pd.DataFrame({'patient':'v','task':task,'time':times,'window_start':times[0],'target':labels[task].values,'valid':True,f'prob__{task}':rng.random(300)}))
frame=pd.concat(frames,ignore_index=True);frame.to_pickle(root/'predictions.pkl')
reference=events.loc[events.Label.eq('arousal'),['Starttime','Endtime']]
reference.to_pickle(root/'reference.pkl')
stitch_mad_predictions(frame).to_pickle(root/'stitched.pkl')
selection=select_mad_thresholds(frame,{'v':reference})
(root/'selection.json').write_text(json.dumps(selection))
selected_counts, selected_matrices = score_mad_recording(frame, {'v': reference}['v'], arousal_thresholds=[selection['arousal_threshold']], wake_thresholds=[selection['wake_threshold']])
(root/'selected_score.json').write_text(json.dumps({'events': selected_counts[selection['arousal_threshold']], 'matrices': {task: values[selection[f'{task}_threshold']].tolist() for task, values in selected_matrices.items()}}))
counts,matrices=score_mad_recording(frame,reference,arousal_thresholds=[0.375],wake_thresholds=[0.625])
(root/'counts.json').write_text(json.dumps(counts))
np.savez(root/'matrices.npz',arousal=matrices['arousal'][.375],wake=matrices['wake'][.625])

import json
from pathlib import Path
import numpy as np
import pandas as pd
import sleepwalker.models.MAD as module
from sleepwalker.prediction_transforms import probabilities_to_events
from sleepwalker.deployment.evaluation import score_event_overlaps
root=Path(OUTPUT)
source=np.load(root/'channels.npz');captured={};original=module.remove_reference_artifact_rls

def capture(target,reference,**kwargs):
    n=len(captured)//2
    captured[f'target{n}']=target.copy()
    result=original(target,reference,**kwargs)
    captured[f'cleaned{n}']=result.copy()
    return result
module.remove_reference_artifact_rls=capture
module.prepare_mad_recording({k:(source[k],'uV') for k in source.files})
np.savez(root/'rls.npz',**captured)
frame=module.stitch_mad_predictions(pd.read_pickle(root/'predictions.pkl'))
reference=pd.read_pickle(root/'reference.pkl')
replay={}
for task,gap,duration in [('arousal','10s','3s'),('wake','15s','15s')]:
    rows=frame.loc[frame.task.eq(task)]
    for threshold in [i/40 for i in range(1,40)]:
        events=probabilities_to_events(rows,probability_column=f'prob__{task}',threshold=threshold,max_gap=gap,min_duration=duration)
        replay[f'prob__{task}:{threshold}']={'policy':[gap,duration],'events':[[r.Label,r.Starttime.isoformat(),r.Endtime.isoformat()] for r in events.itertuples()], 'counts':score_event_overlaps(events,reference)}
(root/'event_replay.json').write_text(json.dumps(replay))
'''


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=root.parent / 'sleepwalker-tut')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    reference = args.reference.resolve()
    python = (args.python or reference / '.venv/bin/python').resolve()
    checkpoint = (args.checkpoint or reference / 'results/mad-mros/mad-mros-visit1/final/checkpoint.pt').resolve()
    output = root / 'artifacts/parity'
    output.mkdir(parents=True, exist_ok=True)
    archive = subprocess.check_output(['git', '-C', str(reference), 'archive', REFERENCE_COMMIT])
    with tempfile.TemporaryDirectory(prefix='mad-reference-') as temporary:
        destination = Path(temporary)
        subprocess.run(['tar', '-x', '-C', temporary], input=archive, check=True)
        worker = destination / 'generate.py'
        worker.write_text('OUTPUT=' + repr(str(output)) + '\nCHECKPOINT=' + repr(str(checkpoint)) + '\n' + WORKER)
        env = dict(os.environ, PYTHONPATH=str(destination / 'src'), NUMBA_CACHE_DIR=str(destination / 'numba-cache'))
        subprocess.run([str(python), str(worker)], cwd=destination, env=env, check=True)
    fixtures = root / 'tests/fixtures'
    fixtures.mkdir(parents=True, exist_ok=True)
    for name in ('labels.pkl', 'targets.npz', 'events.pkl', 'prepared_events.pkl', 'predictions.pkl', 'stitched.pkl', 'reference.pkl', 'selection.json', 'selected_score.json', 'channels.npz', 'prepared.npz', 'rls.npz', 'event_replay.json'):
        shutil.copyfile(output / name, fixtures / name)
    print('Reference fixtures regenerated; checkpoint weights and predictions are in', output)


if __name__ == '__main__':
    main()
