# -*- coding: utf-8 -*-
"""Build evidence-backed Phase 0 reports; does not modify frozen assets."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.motif_pcst_krlm_s3.src.cache_exporter import write_json
from experiments.motif_pcst_krlm_s3.src.cache_validator import sha256, require

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
HISTORY=Path('D:/motif-phase4-work')
OFFICIAL=HISTORY/'motif-pcst-api-poc-20261117-codex/third_party_sources/KRLM'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def git(*args,cwd=REPO):
    return subprocess.check_output(['git',*args],cwd=cwd,text=True,encoding='utf-8').strip()


def report(name,lines):
    (ROOT/'reports'/name).write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--test-run',required=True)
    args=parser.parse_args()
    diag=read(ROOT/'results/real_cache_diagnostics.json')
    tests=read(ROOT/'results'/args.test_run/'summary.json')
    exposure=read(ROOT/'results/exposure_20261125/exposure.json')
    windows=read(ROOT/'results/environment_windows.json')
    wsl=read(ROOT/'results/environment_wsl.json')
    require(tests['failed']==0 and tests['skipped']==0 and tests['tests']>=45,'all seven test classes must pass')
    require(exposure['missing']==0 and len(exposure['target_graphs'])==25,'incomplete exposure audit')
    before=read(ROOT/'results/preflight_20261125/upstream_code_before.json')
    checks=[dict(path=r['path'],unchanged=sha256(r['path'])==r['sha256']) for r in before]
    require(all(r['unchanged'] for r in checks),'existing P2 files changed')
    official_status=git('status','--porcelain=v1',cwd=OFFICIAL)
    require(not official_status,'third-party original source changed')
    checkpoint=HISTORY/'topology-semantic-stage4-20261102/checkpoints/B2_s1024_step1000.pth'
    checkpoint_sha=sha256(checkpoint)
    require(checkpoint_sha=='1e85a7e85b57afa14b5b79813bab85c0fd075323b16ac05a5948f200c2aed790','frozen checkpoint changed')
    current_code={p.relative_to(ROOT).as_posix():sha256(p) for p in [ROOT/'scripts/export_real_sample.py',*sorted((ROOT/'src').glob('*.py'))]}
    for g in diag['graphs']:
        manifest=read(Path(g['cache'])/'manifest.json')
        require(manifest['exporter_code_sha256']==current_code,'real export used a different working code snapshot')
    integrity=dict(p2_original_files=checks,third_party_head=git('rev-parse','HEAD',cwd=OFFICIAL),third_party_clean=True,
                   third_party_code_sha256={str(p.relative_to(OFFICIAL)):sha256(p) for p in sorted(OFFICIAL.rglob('*.py')) if '.git' not in p.parts},
                   checkpoint=dict(path=str(checkpoint),sha256=checkpoint_sha),
                   branch=git('branch','--show-current'),head=git('rev-parse','HEAD'),remote=git('remote','-v'),
                   tracked_diff=git('diff','--stat'),export_code_matches_current=True,real_run_id=diag['run_id'],test_run_id=args.test_run)
    write_json(ROOT/'results/final_integrity.json',integrity)
    graphs=diag['graphs']
    max_alloc=max(g['resources']['gpu_peak_allocated'] for g in graphs)
    max_reserved=max(g['resources']['gpu_peak_reserved'] for g in graphs)
    max_rss=max(g['resources']['rss_bytes'] for g in graphs)
    v2=REPO/'experiments/motif_pcst_structural_p2'
    pilot=v2/'results/grounded_pcst_v2_pilot'
    pilot_summary=read(pilot/'summary.json')
    fixes=dict(pure_b2='cache[key][0]' in (v2/'p2f/grounded_v2.py').read_text(encoding='utf-8'),
               contrast_eta_zero=read(v2/'configs/grounded_pcst_v2.json')['contrast_eta']==0,
               focus_max_16=read(v2/'configs/grounded_pcst_v2.json')['focus_max']==16)
    require(all(fixes.values()),'required upstream v2 fixes absent')
    write_json(ROOT/'results/upstream_audit.json',dict(v2_path=str(v2),fixes=fixes,code_is_untracked=True,
               v2_report=str(pilot/'report_grounded_pcst_v2_pilot.md'),pilot_queries=pilot_summary['queries'],
               config_sha256=sha256(v2/'configs/grounded_pcst_v2.json'),checkpoint_sha256=checkpoint_sha))
    report('phase0_environment_report.md',[
        '# 本地仓库、资产与环境核验', '',f"日期：2026-11-25。真实工作区：`{REPO}`。",
        f"分支 `{integrity['branch']}`；基线/当前 HEAD `{integrity['head']}`。远端 `{integrity['remote'].splitlines()[0]}`。",
        '当前 worktree 与历史参考 worktree 起点同为 1c8973a；最新 Grounded-PCST-v2 只在当前工作区，尚未提交，绝非旧参考分支里已存在的代码。',
        '开始时仅有 experiments/motif_pcst_structural_p2/ 未跟踪目录；新实验分支从当前 HEAD 建立，原目录完全保留。新增代码与交付也留在工作区，未自动 push/merge。',
        '完整原始 git status/log/worktree 和原代码哈希见 results/preflight_20261125/；结束再次逐文件校验结果见 final_integrity.json。','',
        '## 最新上游资产',f'V2 源码：`{v2}/p2f/grounded_v2.py`。三项修复均实际存在：pure_b2 仅取冻结 B2 gate 通道，边级 contrast_eta=0，focus_max=16（core=12）。',
        'focus_max 是人数上限，不是最大排名：可选4人从13–30名扫描，少数排名>16候选也可能有真实证据，必须以 paths 为准。',
        f'200 条 Pilot：`{pilot}`；报告 report_grounded_pcst_v2_pilot.md，query_ids.json 和每查询 JSON 在四个图子目录。',
        f'V1 真正 raw 全实体分数、关系表示、D*、历史批次调度和 freeze proof：`{v2}/results/46bdfabd6296682ce3f0ee11f436f3d4bfc2cb0026111e76aa8f553ebc11ee89/pilot/<graph>/`。',
        f'检索配置：`{v2}/configs/grounded_pcst_v2.json`；配置哈希见 upstream_audit.json。',
        f'冻结 B2 文件：`{checkpoint}`，SHA256 `{checkpoint_sha}`。',
        f'D* 配置：`{HISTORY}/motif-stage7-asymmetric-20261106/entity_frozen.json`，D-Sender、gamma=.75、alpha=.20、anchor=true；全图统计按历史冻结缓冲逐位验证。',
        '可复用反事实保真度：experiments/p2a_evidence_audit_v21/v21/backbone.py 的 FrozenBackbone 与 FactIndex；p2f/evaluate.py 与历史 full_scores_proof.json。只在本轮独立结果目录写新的导出证明。',
        '实体模型 MLP 输入为128维 [最终64维状态,查询64维]，pre-hook 只读获取前64维；包括非 Top-50 的桥接实体。关系缓存 [query relation,R,64] 包含路径上非查询关系。',
        '历史 P1/Stage7 有 1/(60+rank) RRF 缓存；本轮没有把它当 logit 或实体表示。全实体 raw logits 来自 P2 冻结缓存并以历史16实体查询批次重放核对。','',
        '## 环境',f"Windows Python：`{windows['executable']}`；{windows['python']}；PyTorch {windows['torch']} / CUDA {windows['cuda']}；用于 CPU Mock。",
        f"WSL Ubuntu-24.04（WSL2）：`{wsl['executable']}`；Python {wsl['python'].splitlines()[0]}；PyTorch {wsl['torch']} / CUDA {wsl['cuda']}；GPU可用。",
        f"设备：{wsl['gpu']}，6GB；NumPy {wsl['numpy']} / SciPy {wsl['scipy']}；模块探测 {wsl['modules']}。",
        'pcst_fast 不在共享解释器普通搜索路径，但既有 P2 launcher 的 dependencies 路径包含原插件；本轮复用已有证据，不安装/重编 PCST。没有升级 PyTorch/CUDA，也没有安装 Transformers/PEFT/bitsandbytes 到共享环境。',
        f'实际小样本导出峰值 allocated={max_alloc/1024**2:.2f} MiB，reserved={max_reserved/1024**2:.2f} MiB，进程 RSS={max_rss/1024**2:.2f} MiB。',
        '这些是冻结 MOTIF 小批导出的 PyTorch allocator/RSS 实测，不是 KRLM 7B 显存，不包含桌面其他进程的显存。nvidia-smi 全卡使用约1.6–1.8GiB（含其他桌面应用）。',
        'Windows worktree 的 .git 使用 D:/ 路径，WSL Git 无法直接解析；提交号改由 Windows Git 显式传入。错误现场在 real_01 日志，未改写 .git。'])
    testlines=['# Phase 0 测试报告','',f"最终运行 `{args.test_run}`，真实导出 `{diag['run_id']}`。CPU Mock + 缓存契约检查共 {tests['tests']} 项，{tests['passed']} 通过，失败0，跳过0；pytest耗时见日志（外部进程总时长 {tests['seconds']:.2f}s）。",
               'Mock 使用随机初始化的小型 attention，不能作为真实 KRLM 效果。真实数值仅来自冻结 MOTIF、既有 PCST 证据和只读离线统计。','', '|测试文件|子项|失败/跳过|','|---|---:|---|']
    for key,value in tests['by_file'].items():
        testlines.append(f"|{key.split('.')[-1]}.py|{value['tests']}|{value['failed']}/{value['skipped']}|")
    testlines += ['', 'Step-0：FP32、固定种子、确定性CPU与相同attention数值路径，torch.equal 逐位相等，最大绝对误差 **0.0**；未静默放宽容差。',
                  'Step-0 梯度：alpha/KRL适配层非零，编码器/Wp/bp严格零；一次 optimizer.step 后 Step-1 所有这些可训练模块非零且有限；K1+ 全局m=0时插件梯度严格零且适配层仍更新。冻结实体/关系输入 grad=None。',
                  '随机非零 alpha 与非零投影偏置，以及一次训练更新后，m=0 槽位仍严格 torch.equal。无后置LayerNorm。',
                  '1/2/3跳、空路径、padding不串、证据敏感性、两层树GNN、Mode A五种比例与右侧padding mask、Hook实际关键字及拒绝官方不支持的padding均通过。',
                  '真实16条缓存逐条验证事实属于 G_obs、无假设闭合边、正逆规范事实映射正确、CSR包含中间节点与正逆路径关系；还以历史raw logits独立重算候选序列。',
                  '缓存篡改、SHA/图谱/方法版本/embedding_source不匹配、方向错位、重复导出一致性及文件损坏均有负例并被拒绝。',
                  '初始 Mock 有5项失败（池化把特征轴误作序列轴）；已修复轴映射，保留 mock_initial_20261125.log/xml，随后全部通过。未修改零初始化或放宽精确断言。',
                  '真实导出前3次失败现场保留：01 WSL Git路径；02 上游规范事实ID为排序集合而非逐跳排列；03 官方词典部分名称实际是Q编号。已分别显式传提交、按真实edge索引构造逐跳映射、过滤假名称。04成功后补充排名注释和资源限额，以05重新冻结最终导出代码。',
                  '## 覆盖诊断：历史 Pilot 每图50条，只读统计', '|图|MemRecall@50|Top16有证据|Top50有证据|无证据回退|17–50有证据|','|---|---:|---:|---:|---:|---:|']
    for g in graphs:
        m=g['pilot_50_readonly']
        testlines.append(f"|{g['graph']}|{m['MemRecall_at_50']:.2%}|{m['top16_evidence_fraction']:.2%}|{m['top50_evidence_fraction']:.2%}|{m['zero_evidence_fallback_fraction']:.2%}|{m['ranks17_50_evidence_fraction']:.4%}|")
    testlines += ['', '该200条统计复用旧全实体分数/证据，没有新跑模型评测；16条真正导出样本另见 real_cache_diagnostics.json。Mode B 不改变候选列表，因而没有额外候选槽位召回损失；不能由此推断训练后的排序或MRR必定保持。',
                  '## 泄漏结论边界','新增数据流的零泄漏检查全部通过；但源域预训练事实含目标测试答案，见 dataset_exposure_audit.md。这种历史评测污染不可能被局部缓存单测消除，不能笼统声称整个研究无泄漏。']
    report('phase0_test_report.md',testlines)
    summary=['# Phase 0 总结与验收门','', '**最终结论：No-Go（当前配置不得进入 RTX 4090 正式训练/独立盲测）。**',
             '本地工程模块与全部7类测试已完成。阻断来自真实数据审计：冻结骨干的源域预训练事实直接包含目标测试答案，当前25图没有真正独立的跨源盲测图。新增缓存零泄漏通过，并不能消除预训练暴露。',
             '若只评估代码接口成熟度，可继续小模型接口适配；这不是放行4090或声称已复现KRLM。另有官方PT内容/许可证未核验，以及官方入口/依赖/padding/checkpointing差异，原本也最多满足Conditional Go。','',
             '## 仓库与新增资产',f"仓库 `{REPO}`；分支 `{integrity['branch']}`；HEAD `{integrity['head']}`。",
             '新增目录 experiments/motif_pcst_krlm_s3/：缓存导出/校验、CSR→路径输入、PathTreeEncoder、Mode A/B、独立KRL Hook/Mock与单向KL、分差融合、7个测试文件、原始数据只读审计/获取、日志/配置/6份报告及实时进度窗口。',
             '历史 P2 与官方KRLM源码未修改；冻结权重SHA、模型参数及D*缓冲前后相同。原有未跟踪V2源码没有被吞并、覆盖或删除。','',
             '## 上游与KRLM', 'v2三项修复真实存在，4图200条Pilot可复用；保留v1/v2版本和来源哈希。v2效果仍只是Pilot，不声称显著优于v1，也不比较不同计时起点的速度。',
             'KRLM官方源码 HEAD 984f7f5e890271a949c8f7b1105ea653f29eb765；已核对完整调用链和Eq.14对应代码。README提供PT+数据链接，Git内只有结构权重与示例词典；完整PT实际内容/许可未验证，未下载7B。',
             '关键改写：独立loader解决pretrain导入motif与main导入KGFM差异，显式config.structure_fq，Padding Mask包装器，checkpoint传记忆，GQA与dtype边界；原生默认不等于全32层注入。','',
             '## 25图与源图重叠', '12 GraIL +13 InGram（已与作者arXiv v2数据表核对），全部原始文件CPU审计完成，缺失0；三源图独立列为源域训练图。25目标按优先级分为2张开发选参、23张历史/来源家族已暴露；其中15张未找到精确版本本地模型指标，绝不声称其已逐图跑过。独立跨源盲测为0。',
             'FB/WN GraIL各4版本的全部原始事实都包含在对应源域训练快照中，包含test_ind真值。FBIngram_25测试事实4969/5716（86.93%）出现在FB源域训练快照；WKIngram_25为280/1131（24.76%）出现在CoDEx-M。',
             'ILPC-small全体规范事实与CoDEx-M交集94811/105386（89.97%），test为2601/2902（89.63%），永久剔除。NELL/NL的三源词面重叠为0也不恢复开发/历史来源盲测资格。','',
             '## 真实缓存',f"运行 `{diag['run_id']}`，每图4条，共16条；全部64维，候选[4,50]与表示[4,50,64]，真实全实体logits重放均逐位一致。",
             '|图|节点CSR总项|关系CSR总项|Top50外节点累计|非查询关系累计|实体文本覆盖|','|---|---:|---:|---:|---:|---:|']
    for g in graphs:
        summary.append(f"|{g['graph']}|{g['dimensions']['subg_node_embs'][0]}|{g['dimensions']['subg_rel_embs'][0]}|{g['bridges_outside_top50']}|{g['nonquery_relation_entries']}|{g['text_coverage_rate']:.2%}|")
    summary += ['', 'CSR只保存每查询S_q的唯一节点/关系，包含正逆关系；实体/关系表示均为冻结模型真实查询条件化状态。Top50外节点项统计含S_q所有端点，不只严格内部桥接点，不跨查询去重。无名称的WN实体显式匿名，融合gamma=0。',
                '## 模块与测试', 'Mode B完整50槽、alpha全零、显式二值mask与训练后无证据向量恒等；Mode A支持五种50总槽比例、类型嵌入、右侧补零和有效mask。PathTreeEncoder支持1–3跳、注意力聚合、可选2层S_q GNN和空路径严格零。',
                'MarginGatedFusion为固定未拟合门控，接收原始结构分/语言分/分差/事实数/文本标记；匿名严格纯结构回退。没有引入目标图实体/关系ID可学习表。',
                f"最终7/7类、{tests['passed']}/{tests['tests']}子项通过，失败0、跳过0。Step0最大误差0；Step0/Step1/K1+精确梯度断言通过，无新增数值不一致或梯度阻断。",
                '未实现并未声称完成：官方7B模型端到端、真实预测头/蒸馏训练、NF4/BF16/SDPA/Flash/checkpoint适配的实测、Mode A正式官方padding包装器、各比例搜索及4090显存测量。',
                f'3060 Laptop（6GB）仅冻结MOTIF小批推理：allocated峰值{max_alloc/1024**2:.2f}MiB、reserved {max_reserved/1024**2:.2f}MiB、RSS {max_rss/1024**2:.2f}MiB；CPU完成Mock。未跑7B/8B训练、未调用外部LLM API、未做25图全量模型评测。','',
                '## Phase 1前必须解决', '1. 独立来源与暴露协议：为后续确认实验取得尚未用于选择、且未被冻结预训练来源覆盖的新来源图，预注册观察图/查询/选参边界；或另设从预训练中排除目标来源的检查点。不得在本轮修改冻结骨干来掩盖问题。',
                '2. 官方PT与底座：核验下载资产、许可、revision、tokenizer/config及checkpoint键；不可用则先源域小模型完整闭环，不把Mock称作复现。',
                '3. 独立适配层修复命名空间、GQA、显式结构层频率、padding、dtype和checkpoint记忆传递；先微型模型+单向结构锚定蒸馏测试，再单查询真实PT推理。',
                '4. 若以后放行4090，先做单步峰值显存实测，冻结LLM/结构骨干并只开放白名单插件/KRL层；K1+同训练步数、v1/v2及embedding_source Track-A/B对照均预先固定。',
                '本轮止于Phase 0，未自动推进Phase 1。全部结果索引见 README.md、final_integrity.json 和 ARTIFACT_MANIFEST.json。']
    report('phase0_summary.md',summary)
    # Existing generated exposure report is supplemented with scientific gates.
    ep=ROOT/'reports/dataset_exposure_audit.md'
    existing=ep.read_text(encoding='utf-8').split('\n## 源域污染与验收门')[0]
    ep.write_text(existing+'\n## 源域污染与验收门\n\nFB/WN GraIL所有版本的test_ind及valid_ind都在相应预训练源事实中；不能以局部G_obs不含测试边就声称零样本独立性。FB-25测试4969/5716与FB训练源重叠；WK-25测试280/1131与CoDEx-M重叠。\n\n这是实际历史预训练暴露/评测污染，不是本轮缓存插入测试边。新增检索数据流测试通过，但当前完整协议仍为No-Go；必须隔离来源与确认评测才能解除。\n\n25图定义也已核对作者数据表：https://arxiv.org/html/2510.13909v2（12 IndE +13 IndER，另3源图）。\n',encoding='utf-8')
    print(json.dumps(dict(final_gate='No-Go',reason='historical pretraining/test fact contamination; no independent blind source',tests=tests['passed'],integrity=True),ensure_ascii=False))


if __name__=='__main__':
    main()
