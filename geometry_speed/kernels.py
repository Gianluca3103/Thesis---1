"""Same nearest indices as the existing cKDTree implementation, including ties."""
from contextlib import contextmanager
import torch
from scipy.spatial import cKDTree


def coordinates(x):
    p = x.detach().cpu().numpy()
    if p[:,0].any():
        raise ValueError('LiDiff requires one scan per batch')
    return p[:,1:]


def gpu_neighbors(full,part):
    from pykeops.torch import LazyTensor
    a = LazyTensor(full[:,None,1:].float().contiguous())
    b = LazyTensor(part[None,:,1:].float().contiguous())
    return ((a-b)**2).sum(-1).Kmin_argKmin(2,dim=1,backend='GPU')


class Matcher:
    """Cache indices only while the *ordered* support and query coordinates agree."""
    def __init__(self, gpu=False, audit=False):
        self.gpu = gpu
        self.audit = audit
        self.calls = self.hits = self.gpu_calls = self.verified = 0
        self.reset()

    def reset(self):
        self.part = self.tree = None
        self.seen = {}

    def reference(self,full,part):
        if self.tree is None:
            self.tree = cKDTree(coordinates(part))
        idx = self.tree.query(coordinates(full),workers=4)[1]
        return torch.as_tensor(idx,device=full.device)

    def nearest(self,full,part):
        if not len(full) or not self.gpu:
            return self.reference(full,part)
        # Sparse coordinates are integers. Within this bound all squared
        # XYZ distances fit exactly in FP32 (3 * 2304**2 < 2**24).
        if (full.dtype not in (torch.int32,torch.int64) or
                part.dtype not in (torch.int32,torch.int64) or
                full.abs().max().item()>1152 or part.abs().max().item()>1152):
            return self.reference(full,part)
        distances,indices = gpu_neighbors(full,part)
        self.gpu_calls += 1
        ids = indices[:,0].long().clone()
        tied = distances[:,0]==distances[:,1]
        if tied.any():
            ids[tied] = self.reference(full[tied],part)
        return ids

    def __call__(self,x_full,x_part):
        full,part = x_full.C,x_part.C
        self.calls += 1
        if len(part)==1:
            # Unconditional branch has a single occupied voxel.
            ids = torch.zeros(len(full),dtype=torch.long,device=full.device)
            self.hits += 1
        else:
            if self.part is None or not torch.equal(self.part,part):
                self.reset()
                self.part = part.detach().clone()
            cached = self.seen.get(len(full))
            if cached is not None and torch.equal(cached[0],full):
                self.hits += 1
                ids = cached[1]
            else:
                ids = self.nearest(full,part)
                if len(self.seen)>=5:
                    self.seen.clear()
                self.seen[len(full)] = full.detach().clone(),ids
        if self.audit:
            tree = cKDTree(coordinates(part))
            ref = tree.query(coordinates(full),workers=4)[1]
            if not torch.equal(ids.cpu(),torch.as_tensor(ref)):
                raise ValueError('LiDiff index mismatch on development scan')
            self.verified += 1
        return x_part.F[ids.to(x_part.F.device)]


class Allocator:
    """Keep PyTorch blocks available to the next layer in this worker."""
    def empty_cache(self):
        pass

    def __getattr__(self,key):
        return getattr(torch.cuda,key)


@contextmanager
def configuration(model,job,option,audit=False):
    if job=='patchscene10':
        from baselines.patchscene.adapter import chunked
        denoise = model.net.ema_model.denoise_fn
        previous = denoise.forward,model.manual,model.steps
        try:
            model.steps = 10
            model.manual = int(option)
            denoise.forward = chunked(type(denoise).forward.__get__(denoise),model.manual)
            yield None
        finally:
            denoise.forward,model.manual,model.steps = previous
    elif option=='original':
        yield None
    else:
        if job!='lidiff' or option not in ('cached','keops') or model.steps!=50:
            raise ValueError('Unexpected release configuration')
        net = model.net
        matcher = Matcher(gpu=option=='keops',audit=audit)
        # The release binding creates a private TorchAPI for this pipeline.
        # Avoid changing global torch.cuda or the installed PyTorch package.
        api = net.completion_loop.__func__.__globals__['torch']
        if api is torch or 'cuda' in vars(api):
            raise ValueError('Expected the private LiDiff TorchAPI')
        previous = net.model.match_part_to_full
        try:
            net.model.match_part_to_full = matcher
            api.cuda = Allocator()
            yield matcher
        finally:
            net.model.match_part_to_full = previous
            del api.cuda
            matcher.reset()
