"""Pin independent source trees. Never invoke setup.py or change shared packages."""
import subprocess
from urllib.request import urlopen
from zipfile import ZipFile
from vod_a.release import read, fixed, sha
from .data import BASE

MODELS = ('radar_diffusion','patchscene','a2cflow','lidiff')


def manifest(model):
    return read(BASE/model/'manifest.json')


def source(out,model,download=False):
    cfg = manifest(model)
    folder = out/'upstream'/(model+'-'+cfg['commit'][:10])
    def git(*args):
        return subprocess.check_output(['git','-C',str(folder),*args],text=True).strip()
    if download and not folder.exists():
        folder.mkdir(parents=True)
        git('init','-q')
        git('remote','add','origin','https://github.com/'+cfg['repo']+'.git')
    if download and not (folder/'.ready').exists():
        if model == 'radar_diffusion':
            git('sparse-checkout','init','--cone')
            git('sparse-checkout','set','codes/config/deraining/models/modules','codes/utils')
            git('config','remote.origin.promisor','true')
            git('config','remote.origin.partialclonefilter','blob:none')
        git('fetch','--depth=1','origin',cfg['commit'])
        git('checkout','--detach',cfg['commit'])
        (folder/'.ready').write_text(cfg['commit'])
    if git('rev-parse','HEAD') != cfg['commit'] or git('status','--porcelain','-uno'):
        raise ValueError('Unexpected or modified upstream '+str(folder))
    return folder


def weights(out,model):
    dest = out/'weights'/model
    dest.mkdir(parents=True,exist_ok=True)
    for name,row in manifest(model)['weights'].items():
        url,size = row[:2]
        path = dest/name
        if not path.exists():
            tmp = path.with_suffix('.part')
            if model == 'patchscene':
                from vod_wide.detector_download import fetch
                fetch(row[2],tmp,size)
            else:
                with urlopen(url,timeout=120) as r,tmp.open('wb') as f:
                    for part in iter(lambda:r.read(2**20),b''):
                        f.write(part)
                        if f.tell() > (size or 3*2**30):
                            raise ValueError(name)
            candidate = tmp
        else:
            candidate = path
        digest = sha(candidate)
        if (size and candidate.stat().st_size != size) or (model=='a2cflow' and digest != row[2]):
            raise ValueError(name)
        with candidate.open('rb') as f:
            header = f.read(2)
        if model != 'lidiff' or header==b'PK':
            with ZipFile(candidate) as z:
                if z.testzip() or not any(k.endswith('/data.pkl') for k in z.namelist()):
                    raise ValueError(name)
        elif not header.startswith(b'\x80'):
            raise ValueError('Invalid LiDiff checkpoint header')
        fixed(dest/(name+'.json'),dict(source=url,sha256=digest,bytes=candidate.stat().st_size))
        if candidate != path:
            candidate.rename(path)
        print(name,digest)


def check(path):
    if sha(path) != read(path.parent/(path.name+'.json'))['sha256']:
        raise ValueError('Checkpoint changed: '+str(path))
