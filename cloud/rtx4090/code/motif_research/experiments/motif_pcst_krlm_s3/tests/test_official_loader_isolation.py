import inspect
import ast
import sys
import pytest
import torch
from phase05_helpers import official,tiny,batch,OFFICIAL
from experiments.motif_pcst_krlm_s3.src.krlm_official_loader import OfficialImports


def test_official_namespace_does_not_override_frozen_motif():
    import motif
    import motif.models
    original={key:value for key,value in sys.modules.items() if key=='motif' or key.startswith('motif.')}
    modules=official()
    assert original=={key:value for key,value in sys.modules.items() if key=='motif' or key.startswith('motif.')}
    assert modules.entrypoint_bindings['pretrain.MOTIF'] is modules.kg.KnowledgeEncoder
    assert modules.entrypoint_bindings['main.KnowledgeEncoder'] is modules.kg.KnowledgeEncoder
    assert motif.models.MOTIF is not modules.kg.KnowledgeEncoder
    assert inspect.getsourcefile(modules.kg.KnowledgeEncoder).startswith(str(OFFICIAL))
    for filename,declared in (('pretrain.py','motif.models'),('main.py','KGFM.models')):
        tree=ast.parse((OFFICIAL/filename).read_text(encoding='utf-8'))
        imports=[node for node in tree.body if isinstance(node,ast.ImportFrom) and node.module==declared]
        isolated=ast.fix_missing_locations(OfficialImports(modules.prefix).visit(ast.Module(body=imports,type_ignores=[])))
        namespace={}
        exec(compile(isolated,str(OFFICIAL/filename),'exec'),namespace)
        assert namespace['MOTIF' if filename=='pretrain.py' else 'KnowledgeEncoder'] is modules.kg.KnowledgeEncoder


@pytest.mark.parametrize('gqa',[False,True])
@pytest.mark.parametrize('mode,ids',[('official_default',[0]),('every_layer',[0,1,2,3]),('top_half_only',[2,3])])
def test_explicit_structure_frequency_and_real_classes(gqa,mode,ids):
    model=tiny(gqa,'K5',mode)
    modules=official()
    assert isinstance(model.llm,modules.llama.LlamaForKGReasoning)
    assert isinstance(model.llm.model.layers[0],modules.llama.LlamaDecoderLayer)
    assert isinstance(model.llm.model.layers[0].self_attn,modules.llama.LlamaAttention)
    assert isinstance(model.predictor,modules.prediction.LQLModel)
    assert isinstance(model.predictor.tail_context_retriever,modules.kg.EntityNBFNet)
    assert model.llm.injected_layer_ids==ids
    for index,layer in enumerate(model.llm.model.layers):
        assert layer.self_attn.inject_memory==(index in ids)
    assert all(not p.requires_grad for n,p in model.named_parameters() if n.startswith('llm.') and '.structure_' not in n)
    logits=model(batch())
    assert logits.shape==(16,50) and torch.isfinite(logits).all()
    logits.square().mean().backward()
    for index,layer in enumerate(model.llm.model.layers):
        gradient=layer.self_attn.structure_q_proj.weight.grad
        assert (gradient is not None)==(index in ids)
        if gradient is not None:
            assert torch.isfinite(gradient).all() and torch.count_nonzero(gradient)>0


def test_official_decoder_torch_backend_against_dense_native_orientation():
    model=tiny(False,'K1')
    layer=model.predictor.tail_context_retriever.layers[0]
    inputs=torch.randn(2,4,64,requires_grad=True)
    relations=torch.randn(2,3,64,requires_grad=True)
    boundary=torch.randn_like(inputs)
    edges=torch.tensor([[0,0,2,3],[1,2,1,0]])
    relids=torch.tensor([0,1,2,0]); weights=torch.tensor([.5,1.,.3,.7])
    result=layer.message_and_aggregate(edges,inputs,relations,boundary,relids,weights,edges[1],4)
    adjacency=torch.zeros(3,4,4)
    for i in range(4):
        adjacency[relids[i],edges[0,i],edges[1,i]]+=weights[i]
    expected=torch.einsum('rij,bjd,brd->bid',adjacency,inputs,relations)+boundary
    error=float((result-expected).abs().max())
    print('native sum vs independent dense reference max_abs_error=',error)
    assert torch.allclose(result,expected,atol=1e-6,rtol=1e-6)
