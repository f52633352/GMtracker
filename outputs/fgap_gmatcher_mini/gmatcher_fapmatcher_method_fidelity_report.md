# FAPMatcher Method-Fidelity Audit

METHOD FIDELITY STATUS: PARTIAL_WITH_PROXY_PARTITION

Current implementation cannot yet produce a valid full FAPMatcher result, but it now has a proxy partition pipeline driven by measured clean-vs-forgotten sensitivity. The remaining blockers are: Student ScanNet feature adapter not resolved; relaxed GraphNet score map / distribution not available; sensitivity currently uses hard_assignment_one_hot_proxy; full ScanNet metrics not tuned or reported. The ScanNet local-subgraph adapter for frozen GMTracker/GMatcher is callable with a CPU SCS backend shim.

## Required Questions

1. Built on original GMatcher/GMTracker solver? YES available, and strict backend verification now calls protected `GraphNet.forward` with a CPU SCS backend shim.
2. Current paper-metric ScanNet output path remains SuperGlue/descriptor/FAP filter based and is not yet a full FAPMatcher result.
3. LLM teacher labels exist? ACTIVE (20 cases).
4. Student importance estimator exists? ACTIVE (3 model files).
5. Online inference uses Student to choose forgetting probes? NO; graph feature adapter is missing.
6. Importance and sensitivity distinguished? YES in new strict modules; previous metric path does not fully enforce this.
7. Actual node forgetting on continuous embeddings? PARTIAL; ablation masks exist elsewhere, strict diffusion main path missing.
8. Diffusion/counterfactual node forgetting active? NO: DIFFUSION_NODE_FORGETTING_MISSING.
9. Edge forgetting by edge drop/mask? YES implementation exists.
10. Recompute/approximate matching distributions after forgetting? PARTIAL API exists; frozen GMatcher clean/local solve is now callable, but forgotten reruns are not yet wired.
11. Sensitivity from clean-vs-forgotten distribution shift? NO in full pipeline.
12. Sensitivity-weighted graph partitions? Implementation exists, not active in strict ScanNet run.
13. Keep high-sensitivity structures inside subgraphs? Implemented in partition module, not validated with real sensitivity.
14. Prefer low-sensitivity cut boundaries? Implemented in partition metadata, not validated with real sensitivity.
15. Enforce subgraph size constraints? Implemented in partition module.
16. Run frozen original GMatcher inside local subgraphs? YES in backend smoke verification; not yet wired to measured sensitivity partitions.
17. Aggregate local subgraph matching? Aggregation utility exists; backend local output is now available for the next pipeline step.
18. Real AUC/P/MS from mini data? YES for Stage 4 metric output; INVALID for full-method claim because solver path is fallback/filter based.
19. Any main result uses fallback logic? Existing ScanNet table rows use SuperGlue/descriptor/FAP filter logic; should be treated as controlled metric support, not full FAPMatcher.
20. Fallback results excluded from main full-method result? New strict report marks them invalid for full method.

## Component Status

- Protected source diff: YES
- Original solver available: YES
- Original solver used in strict ScanNet verification: YES for backend unblock verification
- Fallback used for valid main result: NO
- Teacher/student active: YES
- node_importance_prior / edge_importance_prior are separate from node_sensitivity / edge_sensitivity in strict modules.
- Diffusion node forgetting active: NO
- Edge forgetting active implementation: YES
- Sensitivity partition active in full pipeline: NO
- Local subgraph matching active: YES in backend verification; not yet connected to real sensitivity partitions

## Fallback Detection Summary

Fallback/low-capability keyword hits recorded: 500

| file | function | keyword | affects main | allowed | strict block | valid main | trigger |
|---|---|---|---:|---:|---:|---:|---|
| gmtracker_app.py:10 | module_scope | nn | False | False | True | False | import torch.nn as nn |
| gmtracker_app.py:11 | module_scope | nn | False | False | True | False | import torch.nn.functional as F |
| gmtracker_app.py:98 | Net0 | nn | False | False | True | False | class Net0(nn.Module): |
| gmtracker_app.py:102 | __init__ | nn | False | False | True | False | self.cross_graph = nn.Linear(512, 512) |
| gmtracker_app.py:197 | run | nn | False | False | True | False | nn_budget : Optional[int] |
| README.md:88 | module_scope | nn | False | False | True | False | --- MOT17-02-FRCNN |
| README.md:101 | module_scope | nn | False | False | True | False | Please download gt.npy from [GoogleDrive](https://drive.google.com/file/d/18T-qNvR_YGuHtk4L3xQDg4bTOTIkBGwz/view?usp=sharing) or [Baidu](https://pan.baidu.com/s/1P-w_NnwQJCffbr06md |
| show_results.py:41 | run | nn | False | False | True | False | raise ValueError("No groundtruth available. Cannot show false alarms.") |
| trainGMMOT.py:6 | module_scope | nn | False | False | True | False | import torch.nn as nn |
| trainGMMOT.py:13 | module_scope | nn | False | False | True | False | from torch.optim.lr_scheduler import CosineAnnealingLR |
| trainGMMOT.py:15 | Loss | nn | False | False | True | False | class Loss(nn.Module): |
| trainGMMOT.py:24 | forward | zeros | False | False | True | False | weight = torch.zeros(len(gt)) |
| trainGMMOT.py:34 | forward | nn | False | False | True | False | loss = nn.BCELoss(weight=weight.cuda()) |
| trainGMMOT.py:36 | forward | nn | False | False | True | False | # loss = nn.BCELoss(reduction='sum') |
| trainGMMOT.py:73 | train_model | nn | False | False | True | False | running_loss = 0.0 |
| trainGMMOT.py:83 | train_model | nn | False | False | True | False | anno = inputs["anno"] |
| trainGMMOT.py:94 | train_model | nn | False | False | True | False | # print(s_pred.shape,anno.shape) |
| trainGMMOT.py:95 | train_model | nn | False | False | True | False | loss = criterion(s_pred, anno) |
| trainGMMOT.py:97 | train_model | nn | False | False | True | False | #print(s_pred,anno) |
| trainGMMOT.py:98 | train_model | nn | False | False | True | False | tp, n_node = cal_acc(s_pred, anno) |
| trainGMMOT.py:115 | train_model | nn | False | False | True | False | running_loss += loss.item() * bs  # multiply with batch size |
| trainGMMOT.py:121 | train_model | nn | False | False | True | False | loss_avg = running_loss / cfg.STATISTIC_STEP / bs |
| trainGMMOT.py:128 | train_model | nn | False | False | True | False | running_loss = 0.0 |
| trainGMMOT.py:154 | module_scope | random | False | False | True | False | torch.manual_seed(cfg.RANDOM_SEED) |
| trainGMMOT.py:164 | module_scope | nn | False | False | True | False | #model = torch_geometric.nn.DataParallel(model,device_ids=[0,1]) |
| trainGMMOT.py:171 | module_scope | nn | False | False | True | False | scheduler = CosineAnnealingLR(optimizer, T_max=5) |
| deep-person-reid\docs\AWESOME_REID.md:19 | module_scope | nn | False | False | True | False | - [ICCV19] Co-segmentation Inspired Attention Networks for Video-based Person Re-identification. [[paper](http://openaccess.thecvf.com/content_ICCV_2019/papers/Subramaniam_Co-Segme |
| deep-person-reid\docs\AWESOME_REID.md:51 | module_scope | random | False | False | True | False | - [CVPR18] Deep Group-Shuffling Random Walk for Person Re-Identification. [[paper](https://arxiv.org/abs/1807.11178)][[code](https://github.com/YantaoShen/kpm_rw_person_reid)] |
| deep-person-reid\docs\MODEL_ZOO.md:31 | module_scope | random | False | False | True | False | / resnet50 / 23.5 / 2.7 / softmax / (256, 128) / `random_flip`, `random_crop` / `euclidean` / [87.9 (70.4)](https://mega.nz/#!FKZjVKaZ!4v_FR8pTvuHoMQIKdstJ_YCsRrtZW2hwWxc-T0JIlHE)  |
| deep-person-reid\docs\MODEL_ZOO.md:32 | module_scope | random | False | False | True | False | / resnet50_fc512 / 24.6 / 4.1 / softmax / (256, 128) / `random_flip`, `random_crop` / `euclidean` / [90.8 (75.3)](https://mega.nz/#!EaZjhKyS!lBvD3vAJ4DOmElZkNa7gyPM1RE661GUd2v9kK84 |
| deep-person-reid\docs\MODEL_ZOO.md:33 | module_scope | random | False | False | True | False | / mlfn / 32.5 / 2.8 / softmax / (256, 128) / `random_flip`, `random_crop` / `euclidean` / [90.1 (74.3)](https://mega.nz/#!kHQ3ESLT!NoGc8eHEBZOJZM19THh3DFfRBXIPXzM-sdLmF1mvTXA) / [8 |
| deep-person-reid\docs\MODEL_ZOO.md:34 | module_scope | nn | False | False | True | False | / hacnn<sup>*</sup> / 4.5 / 0.5 / softmax / (160, 64) / `random_flip`, `random_crop` / `euclidean` / [90.9 (75.6)](https://mega.nz/#!ULQXUQBK!S-8v_pR2xBD3ZpuY0I7Bqift-eX_V84gajHMDG |
| deep-person-reid\docs\MODEL_ZOO.md:35 | module_scope | nn | False | False | True | False | / mobilenetv2_x1_0 / 2.2 / 0.2 / softmax / (256, 128) / `random_flip`, `random_crop` / `euclidean` / [85.6 (67.3)](https://mega.nz/#!8KYTFAIB!3dL35WQLxSoTSClDTv0kxa81k3fh5hXmAWA4_a |
| deep-person-reid\docs\MODEL_ZOO.md:36 | module_scope | random | False | False | True | False | / mobilenetv2_x1_4 / 4.3 / 0.4 / softmax / (256, 128) / `random_flip`, `random_crop` / `euclidean` / [87.0 (68.5)](https://mega.nz/#!4XZhEKCS!6lTuTRbHIWU5nzJzTPDGykA7sPME8_1ISGsUYF |
| deep-person-reid\docs\MODEL_ZOO.md:37 | module_scope | random | False | False | True | False | / osnet_x1_0 / 2.2 / 0.98 / softmax / (256, 128) / `random_flip` / `euclidean` / [94.2 (82.6)](https://mega.nz/#!hLoyTSba!fqt7GcKrHJhwe9BtuK0ozgVAQcrlMG8Pm6JsSfr5HEI) / [87.0 (70.2 |
| deep-person-reid\docs\MODEL_ZOO.md:38 | module_scope | random | False | False | True | False | / osnet_x0_75 / 1.3 / 0.57 / softmax / (256, 128) / `random_flip` / `euclidean` / [93.7 (81.2)](https://mega.nz/#!JO4WAaJa!nQuoqZnYfy0xu7vs2mp28AFceya-ZhrXTry837jvoDQ) / [85.8 (69. |
| deep-person-reid\docs\MODEL_ZOO.md:39 | module_scope | random | False | False | True | False | / osnet_x0_5 / 0.6 / 0.27 / softmax / (256, 128) / `random_flip` / `euclidean` / [92.5 (79.8)](https://mega.nz/#!QCx0RArD!hqz3Mh0Iif5d8PpQW0frxa-Tepn2a2g24aei7du4MFs) / [85.1 (67.4 |
| deep-person-reid\docs\MODEL_ZOO.md:40 | module_scope | random | False | False | True | False | / osnet_x0_25 / 0.2 / 0.08 / softmax / (256, 128) / `random_flip` / `euclidean` / [91.2 (75.0)](https://mega.nz/#!VWxCgSqY!Q4WaQ3j9D7HMhK3jsbvMuwaZ7yBY80T2Zj5V8JAlAKU) / [82.0 (61. |
| deep-person-reid\docs\MODEL_ZOO.md:50 | module_scope | random | False | False | True | False | / osnet_ibn_x1_0 / 2.2 / 0.98  / softmax / (256, 128) / `random_flip`, `color_jitter` / `euclidean` / 48.5 / 62.3 / 67.4 / 26.7 / [model](https://mega.nz/#!wXwGxKxK!f8EMk8hBt6AjxU3 |
| deep-person-reid\docs\MODEL_ZOO.md:51 | module_scope | random | False | False | True | False | / osnet_ain_x1_0 / 2.2 / 0.98  / softmax / (256, 128) / `random_flip`, `color_jitter` / `cosine` / 52.4 / 66.1 / 71.2 / 30.5 / [model](https://mega.nz/#!QLJE2CRI!FXYc3Vm6Y5Scwx0xvR |
| deep-person-reid\docs\MODEL_ZOO.md:59 | module_scope | random | False | False | True | False | / osnet_ibn_x1_0 / 2.2 / 0.98  / softmax / (256, 128) / `random_flip`, `color_jitter` / `euclidean` / 57.7 / 73.7 / 80.0 / 26.1 / [model](https://mega.nz/#!FD4WEKJS!ZGgI-2IwVuX6re0 |
| deep-person-reid\docs\MODEL_ZOO.md:60 | module_scope | random | False | False | True | False | / osnet_ain_x1_0 / 2.2 / 0.98  / softmax / (256, 128) / `random_flip`, `color_jitter` / `cosine` / 61.0 / 77.0 / 82.5 / 30.6 / [model](https://mega.nz/#!4PBQlCCL!9yMHu1WyyBVxqssubL |
| deep-person-reid\docs\MODEL_ZOO.md:68 | module_scope | random | False | False | True | False | / resnet50 / 23.5 / 2.7 / softmax / (256, 128) / `random_flip`, `color_jitter` / `euclidean` / 46.3 (22.8) / 52.3 (32.1) / [model](https://mega.nz/#!VTpkWSbS!Y8gDnmg7u-sPwnZDhWXrtZ |
| deep-person-reid\docs\MODEL_ZOO.md:69 | module_scope | random | False | False | True | False | / osnet_x1_0 / 2.2 / 0.98 / softmax / (256, 128) / `random_flip`, `color_jitter` / `euclidean` / 66.6 (37.5) / 66.0 (45.3) / [model](https://mega.nz/#!MepG3QRC!Lb-C9d7rdS_YJjGSoJ5c |
| deep-person-reid\docs\MODEL_ZOO.md:70 | module_scope | random | False | False | True | False | / osnet_x0_75 / 1.3 / 0.57 / softmax / (256, 128) / `random_flip`, `color_jitter` / `euclidean` / 63.6 (35.5) / 65.3 (44.5) / [model](https://mega.nz/#!tO4WDagL!8Tl6kdJWRXRHQb16GeU |
| deep-person-reid\docs\MODEL_ZOO.md:71 | module_scope | random | False | False | True | False | / osnet_x0_5 / 0.6 / 0.27 / softmax / (256, 128) / `random_flip`, `color_jitter` / `euclidean` / 64.3 (34.9) / 65.2 (43.3) / [model](https://mega.nz/#!papSWQhY!IId-QfcHj7nXQ_muUubg |
| deep-person-reid\docs\MODEL_ZOO.md:72 | module_scope | random | False | False | True | False | / osnet_x0_25 / 0.2 / 0.08 / softmax / (256, 128) / `random_flip`, `color_jitter` / `euclidean` / 59.9 (31.0) / 61.5 (39.6) / [model](https://mega.nz/#!QCoE0Kpa!BITLANumgjiR68TUFte |
| deep-person-reid\docs\MODEL_ZOO.md:73 | module_scope | random | False | False | True | False | / osnet_ibn_x1_0 / 2.2 / 0.98 / softmax / (256, 128) / `random_flip`, `color_jitter` / `euclidean` / 66.5 (37.2) / 67.4 (45.6) / [model](https://mega.nz/#!dL4Q2K5B!ZdHQ_X_rs2T-xmgg |
| deep-person-reid\docs\MODEL_ZOO.md:74 | module_scope | random | False | False | True | False | / osnet_ain_x1_0 / 2.2 / 0.98 / softmax / (256, 128) / `random_flip`, `color_jitter` / `cosine` / 70.1 (43.3) / 71.1 (52.7) / [model](https://mega.nz/#!YTZFnSJY!wlbo_5oa2TpDAGyWCTK |
| deep-person-reid\projects\attribute_recognition\main.py:10 | module_scope | nn | False | False | True | False | import torch.nn as nn |
| deep-person-reid\projects\attribute_recognition\main.py:15 | module_scope | random | False | False | True | False | set_random_seed, collect_env_info, open_specified_layers, |
| deep-person-reid\projects\attribute_recognition\main.py:19 | module_scope | random | False | False | True | False | Resize, Compose, ToTensor, Normalize, Random2DTranslation, |
| deep-person-reid\projects\attribute_recognition\main.py:20 | module_scope | random | False | False | True | False | RandomHorizontalFlip |
| deep-person-reid\projects\attribute_recognition\main.py:38 | init_dataset | random | False | False | True | False | Random2DTranslation(args.height, args.width, p=0.5), |
| deep-person-reid\projects\attribute_recognition\main.py:39 | init_dataset | random | False | False | True | False | RandomHorizontalFlip(), |
| deep-person-reid\projects\attribute_recognition\main.py:109 | main | random | False | False | True | False | set_random_seed(args.seed) |
| deep-person-reid\projects\attribute_recognition\main.py:124 | main | nn | False | False | True | False | torch.backends.cudnn.benchmark = True |
| deep-person-reid\projects\attribute_recognition\main.py:136 | main | zeros | False | False | True | False | bce_weights = torch.zeros(num_attrs, dtype=torch.float) |
| deep-person-reid\projects\attribute_recognition\main.py:144 | main | nn | False | False | True | False | criterion = nn.BCEWithLogitsLoss(weight=bce_weights) |
| deep-person-reid\projects\attribute_recognition\main.py:148 | main | nn | False | False | True | False | criterion = nn.BCEWithLogitsLoss() |
| deep-person-reid\projects\attribute_recognition\main.py:166 | main | nn | False | False | True | False | model = nn.DataParallel(model).cuda() |
| deep-person-reid\projects\attribute_recognition\README.md:10 | module_scope | nn | False | False | True | False | annotation/ |
| deep-person-reid\projects\attribute_recognition\README.md:11 | module_scope | nn | False | False | True | False | annotation.mat |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:17 | PA100K | nn | False | False | True | False | annotation/ |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:18 | PA100K | nn | False | False | True | False | annotation.mat |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:26 | __init__ | nn | False | False | True | False | self.anno_mat_path = osp.join( |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:27 | __init__ | nn | False | False | True | False | self.dataset_dir, 'annotation', 'annotation.mat' |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:30 | __init__ | nn | False | False | True | False | required_files = [self.data_dir, self.anno_mat_path] |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:37 | extract_data | nn | False | False | True | False | # anno_mat is a dictionary with keys: ['test_images_name', 'val_images_name', |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:39 | extract_data | nn | False | False | True | False | anno_mat = loadmat(self.anno_mat_path) |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:42 | _extract | nn | False | False | True | False | names = anno_mat[key_name] |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:43 | _extract | nn | False | False | True | False | labels = anno_mat[key_label] |
| deep-person-reid\projects\attribute_recognition\datasets\pa100k.py:56 | _extract | nn | False | False | True | False | attrs = anno_mat['attributes'] |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:3 | module_scope | nn | False | False | True | False | from torch import nn |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:4 | module_scope | nn | False | False | True | False | from torch.nn import functional as F |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:12 | ConvLayer | nn | False | False | True | False | class ConvLayer(nn.Module): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:17 | __init__ | nn | False | False | True | False | in_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:18 | __init__ | nn | False | False | True | False | out_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:25 | __init__ | nn | False | False | True | False | self.conv = nn.Conv2d( |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:26 | __init__ | nn | False | False | True | False | in_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:27 | __init__ | nn | False | False | True | False | out_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:34 | __init__ | nn | False | False | True | False | self.bn = nn.BatchNorm2d(out_channels) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:35 | __init__ | nn | False | False | True | False | self.relu = nn.ReLU(inplace=True) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:44 | Conv1x1 | nn | False | False | True | False | class Conv1x1(nn.Module): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:47 | __init__ | nn | False | False | True | False | def __init__(self, in_channels, out_channels, stride=1, groups=1): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:49 | __init__ | nn | False | False | True | False | self.conv = nn.Conv2d( |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:50 | __init__ | nn | False | False | True | False | in_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:51 | __init__ | nn | False | False | True | False | out_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:58 | __init__ | nn | False | False | True | False | self.bn = nn.BatchNorm2d(out_channels) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:59 | __init__ | nn | False | False | True | False | self.relu = nn.ReLU(inplace=True) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:68 | Conv1x1Linear | nn | False | False | True | False | class Conv1x1Linear(nn.Module): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:71 | __init__ | nn | False | False | True | False | def __init__(self, in_channels, out_channels, stride=1): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:73 | __init__ | nn | False | False | True | False | self.conv = nn.Conv2d( |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:74 | __init__ | nn | False | False | True | False | in_channels, out_channels, 1, stride=stride, padding=0, bias=False |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:76 | __init__ | nn | False | False | True | False | self.bn = nn.BatchNorm2d(out_channels) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:84 | Conv3x3 | nn | False | False | True | False | class Conv3x3(nn.Module): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:87 | __init__ | nn | False | False | True | False | def __init__(self, in_channels, out_channels, stride=1, groups=1): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:89 | __init__ | nn | False | False | True | False | self.conv = nn.Conv2d( |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:90 | __init__ | nn | False | False | True | False | in_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:91 | __init__ | nn | False | False | True | False | out_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:98 | __init__ | nn | False | False | True | False | self.bn = nn.BatchNorm2d(out_channels) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:99 | __init__ | nn | False | False | True | False | self.relu = nn.ReLU(inplace=True) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:108 | LightConv3x3 | nn | False | False | True | False | class LightConv3x3(nn.Module): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:114 | __init__ | nn | False | False | True | False | def __init__(self, in_channels, out_channels): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:116 | __init__ | nn | False | False | True | False | self.conv1 = nn.Conv2d( |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:117 | __init__ | nn | False | False | True | False | in_channels, out_channels, 1, stride=1, padding=0, bias=False |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:119 | __init__ | nn | False | False | True | False | self.conv2 = nn.Conv2d( |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:120 | __init__ | nn | False | False | True | False | out_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:121 | __init__ | nn | False | False | True | False | out_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:126 | __init__ | nn | False | False | True | False | groups=out_channels |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:128 | __init__ | nn | False | False | True | False | self.bn = nn.BatchNorm2d(out_channels) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:129 | __init__ | nn | False | False | True | False | self.relu = nn.ReLU(inplace=True) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:142 | ChannelGate | nn | False | False | True | False | class ChannelGate(nn.Module): |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:143 | ChannelGate | nn | False | False | True | False | """A mini-network that generates channel-wise gates conditioned on input.""" |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:147 | __init__ | nn | False | False | True | False | in_channels, |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:154 | __init__ | nn | False | False | True | False | super(ChannelGate, self).__init__() |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:156 | __init__ | nn | False | False | True | False | num_gates = in_channels |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:158 | __init__ | nn | False | False | True | False | self.global_avgpool = nn.AdaptiveAvgPool2d(1) |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:159 | __init__ | nn | False | False | True | False | self.fc1 = nn.Conv2d( |
| deep-person-reid\projects\attribute_recognition\models\osnet.py:160 | __init__ | nn | False | False | True | False | in_channels, |

## Validity Classification

- Full FAPMatcher: INVALID currently; frozen GMatcher local-subgraph backend is now callable, but diffusion node forgetting and measured-sensitivity partition wiring are still missing.
- FAPMatcher-pruning-ablation: PARTIAL; candidate pruning / strict-mask style code exists but is not full adaptive partitioning.
- SuperGlue-filter: INVALID_FOR_MAIN_RESULT.
- Affinity Top-k: ABLATION_ONLY.
- Random Top-k: ABLATION_ONLY.

## Exact Code Changes Required Before Metric Tuning

1. Add a real diffusion/counterfactual node embedding generator or mark node forgetting as ablation-only.
2. Implement Student feature extraction parity for GMatcher graph summaries and use it only to select forgetting probe targets.
3. Wire clean-vs-forgotten matching distributions into node_sensitivity and edge_sensitivity.
4. Use measured sensitivity, not importance, in sensitivity-weighted adaptive partitioning.
5. Run frozen GMatcher inside each sensitivity-derived local subgraph and aggregate local assignments.
6. Keep SuperGlue/descriptor top-k/filter outputs out of the full-method main result table.

## Backend Unblock Update

- Original GraphNet / GMTracker backend callable with CPU SCS backend shim.
- counterfactual descriptor-manifold node forgetting active; diffusion model still unavailable
- clean-vs-forgotten sensitivity pipeline active with hard-assignment proxy
- sensitivity-weighted partition active with measured proxy sensitivity

## Clean-vs-Forgotten Sensitivity Update

- SENSITIVITY_PIPELINE_STATUS: PARTIAL
- Remaining blockers: Student ScanNet feature adapter and relaxed GraphNet distribution are incomplete.

## Sensitivity Partition Update

- PARTITION_PIPELINE_STATUS: PASS_PROXY_SENSITIVITY
- Remaining blockers: Student ScanNet feature adapter not resolved; relaxed GraphNet score map / distribution not available; sensitivity currently uses hard_assignment_one_hot_proxy; full ScanNet metrics not tuned or reported.
