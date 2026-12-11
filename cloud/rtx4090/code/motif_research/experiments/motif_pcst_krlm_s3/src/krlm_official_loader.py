"""Private import namespace for unmodified, pinned official KRLM sources.

Only import statements are rewritten in memory; never alias global motif/KGFM,
never execute pretrain/main (their module globals start training).
"""
import ast
import hashlib
import importlib
import importlib.abc
import importlib.util
import sys
import types
from pathlib import Path


class OfficialImports(ast.NodeTransformer):
    def __init__(self,prefix):
        self.prefix=prefix

    def rewrite(self,name):
        if name=='motif' or name.startswith('motif.'):
            return self.prefix+'.KGFM'+name[5:]
        if name in ('util','base_nbfnet','datasets'):
            return self.prefix+'.KGFM.'+name
        if name=='KGFM' or name.startswith('KGFM.'):
            return self.prefix+'.'+name
        if name in ('configs','tasks','loader','model_v2','llama_model','llama3_model','mistral_model'):
            return self.prefix+'.'+name
        return name

    def visit_ImportFrom(self,node):
        if not node.level and node.module:
            original=node.module
            node.module=self.rewrite(original)
            if original=='motif.models':
                node.names=[ast.alias(name='KnowledgeEncoder',asname=item.asname or 'MOTIF') if item.name=='MOTIF' else item for item in node.names]
        return node

    def visit_Import(self,node):
        for alias in node.names:
            original=alias.name
            alias.name=self.rewrite(original)
            if original!=alias.name and alias.asname is None:
                alias.asname=original.split('.')[0]
        return node


class OfficialFinder(importlib.abc.MetaPathFinder,importlib.abc.Loader):
    def __init__(self,root,prefix):
        self.root,self.prefix=root,prefix

    def find_spec(self,fullname,path=None,target=None):
        if not fullname.startswith(self.prefix+'.'):
            return None
        relative=fullname[len(self.prefix)+1:].replace('.','/')
        file=self.root/(relative+'.py')
        if file.exists():
            return importlib.util.spec_from_file_location(fullname,file,loader=self)
        directory=self.root/relative
        if directory.is_dir():
            return importlib.util.spec_from_file_location(fullname,directory/'__init__.py',loader=self,submodule_search_locations=[str(directory)])
        return None

    def create_module(self,spec):
        return None

    def exec_module(self,module):
        file=Path(module.__spec__.origin)
        source=file.read_text(encoding='utf-8') if file.exists() else ''
        tree=ast.fix_missing_locations(OfficialImports(self.prefix).visit(ast.parse(source,str(file))))
        module.__official_source_sha256__=hashlib.sha256(file.read_bytes()).hexdigest() if file.exists() else None
        exec(compile(tree,str(file),'exec'),module.__dict__)


def load_krlm_official_modules(krlm_root):
    # PyTorch2.1 Dynamo references this attribute while importing recent PyG.
    # Materialize Transformers' lazy submodule without patching either package.
    importlib.import_module('transformers.configuration_utils')
    root=Path(krlm_root).resolve()
    if not (root/'llama_model.py').is_file() or not (root/'KGFM/models.py').is_file():
        raise ValueError('real official source tree required')
    protected={key:value for key,value in sys.modules.items() if key=='motif' or key.startswith('motif.')}
    prefix='_krlm_official_'+hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if prefix not in sys.modules:
        package=types.ModuleType(prefix)
        package.__path__=[str(root)]
        package.__package__=prefix
        sys.modules[prefix]=package
        sys.meta_path.insert(0,OfficialFinder(root,prefix))
    modules={name:importlib.import_module(prefix+'.'+name) for name in ('llama_model','KGFM.models','model_v2','configs')}
    after={key:value for key,value in sys.modules.items() if key=='motif' or key.startswith('motif.')}
    if protected!=after:
        raise RuntimeError('official loader polluted project motif namespace')
    return types.SimpleNamespace(prefix=prefix,root=root,llama=modules['llama_model'],kg=modules['KGFM.models'],
        prediction=modules['model_v2'],configs=modules['configs'],
        entrypoint_bindings={'pretrain.MOTIF':modules['KGFM.models'].KnowledgeEncoder,
                             'main.KnowledgeEncoder':modules['KGFM.models'].KnowledgeEncoder})
