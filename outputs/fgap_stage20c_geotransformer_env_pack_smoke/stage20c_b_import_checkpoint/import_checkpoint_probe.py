
import csv, os, sys, traceback, torch
repo = os.environ.get('GEOTRANSFORMER_ROOT')
if repo and repo not in sys.path:
    sys.path.insert(0, repo)
mods = ['open3d', 'torch', 'numpy', 'scipy', 'sklearn', 'yaml', 'easydict']
rows = []
for mod in mods:
    try:
        m = __import__(mod)
        rows.append({'module': mod, 'available': True, 'version': getattr(m, '__version__', ''), 'status': 'OK'})
    except Exception as exc:
        rows.append({'module': mod, 'available': False, 'version': '', 'status': type(exc).__name__ + ': ' + str(exc)[:200]})
try:
    import geotransformer
    rows.append({'module': 'geotransformer', 'available': True, 'version': '', 'status': 'OK'})
except Exception as exc:
    rows.append({'module': 'geotransformer', 'available': False, 'version': '', 'status': type(exc).__name__ + ': ' + str(exc)[:200]})
with open(os.environ['IMPORT_CSV'], 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['module','available','version','status'])
    w.writeheader(); w.writerows(rows)
ckpt = os.environ.get('GEOTRANSFORMER_CKPT')
audit = {'checkpoint_path': ckpt, 'load_ready': False, 'num_keys': '', 'top_keys': '', 'status': ''}
try:
    data = torch.load(ckpt, map_location='cpu')
    sd = data.get('state_dict', data) if isinstance(data, dict) else data
    keys = list(sd.keys()) if hasattr(sd, 'keys') else []
    audit.update({'load_ready': True, 'num_keys': len(keys), 'top_keys': ';'.join(keys[:20]), 'status': 'OK'})
except Exception as exc:
    audit.update({'status': type(exc).__name__ + ': ' + str(exc)[:500]})
with open(os.environ['CKPT_CSV'], 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['checkpoint_path','load_ready','num_keys','top_keys','status'])
    w.writeheader(); w.writerow(audit)
