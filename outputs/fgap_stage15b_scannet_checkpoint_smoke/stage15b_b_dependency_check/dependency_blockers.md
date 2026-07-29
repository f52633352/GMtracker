# Stage 15B Dependency Blockers

## LoFTR
- dependency_ready: `False`
- checkpoint_ready: `True`
- missing_imports: `einops;yacs;kornia;pytorch_lightning`
- blocker: `BLOCKED_DEPENDENCY:einops,yacs,kornia,pytorch_lightning`

## QuadTree/LoFTR
- dependency_ready: `False`
- checkpoint_ready: `True`
- missing_imports: `einops;yacs;kornia;pytorch_lightning`
- blocker: `BLOCKED_DEPENDENCY:einops,yacs,kornia,pytorch_lightning`

## Suggested Isolated Setup
Do not install these into the base environment without approval. Use a dedicated LoFTR/QuadTree environment.

```powershell
python -m pip install einops yacs kornia pytorch-lightning
```

If the cloned repository environment file is preferred, create a separate environment from the repo-provided file and rerun Stage 15B inside it.
