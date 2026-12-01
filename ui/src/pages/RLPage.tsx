import { useApp } from '../lib/store'
import { fmtDuration } from '../lib/format'
import { Icon } from '../components/ui'

/*
 * Agentic RL 的说明页：它讲 RL 是怎么工作的、当前这个 harness
 * 实时是什么配置、以及本项目里各模型各负责什么。它不是训练
 * 控制台：wombatd 不训练模型，权重更新在外部完成，训练好的
 * 检查点换进 wombatd.yaml 的 model.name 才上线。实时数据来自
 * GET /api/config 和 GET /api/health；模型与评测数字是本项目
 * 里实测过的固定记录，见 rl-demo/ 与 deploy/kubernetes/README.md。
 */

const MODELS = [
  {
    name: 'gemma4:31b',
    role: 'wombatd 默认策略模型',
    context: '256K · 文本 + 图片 · 原生函数调用',
    note: '30.7B 密集群；推理、代码与 Agent 任务的主力',
  },
  {
    name: 'qwen3:32b',
    role: 'Eval 对比臂与备选策略',
    context: '混合思考模式 · 工具调用强',
    note: '32.8B 密集群；开思考时先想后答，关掉则像普通 instruct 模型',
  },
  {
    name: 'gemma3:27b',
    role: '通用对话与视觉备选',
    context: '128K · 文本 + 图片',
    note: '27B；在 Ollama 里不支持工具调用，做 Agent 请用 gemma4',
  },
  {
    name: 'Qwen3-1.7B',
    role: 'RL 演示的策略起点（仅 rl-demo）',
    context: '1.7B · MPS + LoRA · GSM8K',
    note: '不接 wombatd；小规模 GRPO 演示用，不代表生产能力',
  },
  {
    name: 'wombat-sft:1.7b',
    role: 'SFT 学生（老师轨迹训出）',
    context: '1.7B · Ollama 本地 · F32 GGUF',
    note: '教师是 gemma4:31b；只做评测用，未上线为默认模型',
  },
  {
    name: 'wombat-qsort:1.7b',
    role: 'GRPO 训练版（quicksort 任务）',
    context: '1.7B · Ollama 本地 · F32 GGUF',
    note: '只训了 8 步、一个任务；评测用，未上线为默认模型',
  },
] as const

const STEPS = [
  ['任务与环境', 'Harness 给出任务、工具、沙箱和工作区，状态可持久化，失败可恢复。'],
  ['采样（rollout）', '策略模型多轮思考、调工具、读观测，直到任务完成或步数用完。'],
  ['奖励', 'Verifier 或裁判按结果打分：答案对不对、测试过没过、格式对不对。'],
  ['优势与更新', '同一任务多条轨迹比好坏（GRPO 组内比较），算梯度更新权重；这一步在外部训练器里，不在 wombatd 里。'],
  ['新检查点上线', '训好的权重换进 wombatd.yaml 的 model.name，重启后生效。'],
  ['评测门', '冻结的评测集复测一次，不过就回滚；奖励信号本身不动，结论才可归因。'],
] as const

export function RLPage() {
  const config = useApp(s => s.config)
  const health = useApp(s => s.health)
  const tools = config?.tools ?? []
  const current = config?.default_model ?? ''
  return (
    <div className="main">
      <div className="topbar"><div className="ttl">Agentic RL</div></div>
      <div className="page">
        <section className="card">
          <h3><Icon name="book" />什么是 Agentic RL</h3>
          <p className="page-intro">
            Agentic RL 是用强化学习训练 Agent 模型的方法：模型在真实环境里多轮行动、调用工具、读回观测，最后按任务结果拿奖励，好的行为被加强、差的被压低，权重随之更新。它和 SFT 不同：SFT 是模仿示范答案，RL 是在环境里试错学出来的。
          </p>
          <p className="page-intro">
            本页只做说明和查看，不训练模型。wombatd 负责跑 Agent、给环境和评测；训练在外部完成，训练好的检查点再换进来。
          </p>
          <p className="page-intro">
            策略模型 → Harness 采样 → 环境（工具/沙箱）→ 奖励 → 外部训练器 → 新检查点 → Harness 上线，循环往复。
          </p>
        </section>

        <section className="card">
          <h3><Icon name="refresh" />它怎么工作</h3>
          <ol className="rl-steps">
            {STEPS.map(([title, body], i) => (
              <li key={title}><b>第 {i + 1} 步 · {title}</b><span>{body}</span></li>
            ))}
          </ol>
        </section>

        <section className="card">
          <h3><Icon name="server" />现在的 Harness（实时）</h3>
          <p className="page-intro">来自 <code>GET /api/config</code> 与 <code>GET /api/health</code>，改 <code>wombatd.yaml</code> 并重启后这里跟着变。</p>
          <dl className="kv">
            <dt>默认模型</dt><dd className="mono">{current || '—'}</dd>
            <dt>版本</dt><dd className="mono">{health?.version ?? '—'}</dd>
            <dt>已运行</dt><dd>{health ? fmtDuration(health.uptime_sec * 1000) : '—'}</dd>
            <dt>权限模式</dt><dd>{config?.permission_modes.join(' · ') || '—'}</dd>
            <dt>Full Access</dt><dd>{config ? (config.full_access ? '已开启：会话可以要求 Full Access' : '未开启') : '—'}</dd>
            <dt>人工确认</dt><dd>{config ? (config.approvals ? '开启' : '关闭') : '—'}</dd>
            <dt>文件面板</dt><dd>{config ? (config.files ? '开启' : '关闭') : '—'}</dd>
            <dt>工具数</dt><dd>{tools.length}</dd>
          </dl>
          <table className="tbl">
            <thead><tr><th>工具</th><th>类别</th><th>只读</th><th>说明</th></tr></thead>
            <tbody>
              {tools.map(t => (
                <tr key={t.name}>
                  <td className="mono">{t.name}</td>
                  <td>{t.category || '—'}</td>
                  <td>{t.read_only ? <Icon name="check" cls="sm ok" /> : ''}</td>
                  <td className="cell-text" title={t.description}>{t.description?.split('\n')[0]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="card">
          <h3><Icon name="table" />模型：各负责什么</h3>
          <p className="page-intro">下面是本项目实际用过的模型，不是全量模型库。换模型要改 <code>wombatd.yaml</code> 的 <code>model.name</code>（和需要时的 <code>base_url</code>），重启 wombatd 生效；Ollama 里的模型要先 <code>ollama pull</code>。</p>
          <table className="tbl">
            <thead><tr><th>模型</th><th>在本项目里的角色</th><th>上下文 / 工具</th><th>备注</th></tr></thead>
            <tbody>
              {MODELS.map(m => (
                <tr key={m.name}>
                  <td className="mono">{m.name}{m.name === current ? ' · 当前默认' : ''}</td>
                  <td>{m.role}</td>
                  <td>{m.context}</td>
                  <td className="cell-text">{m.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>

        <section className="card">
          <h3><Icon name="sparkle" />RL 演示结果（rl-demo，小规模）</h3>
          <p className="page-intro">
            在 Mac 上用 Qwen3-1.7B、LoRA、TRL 的 GRPO 训了 24 步（128 个 GSM8K prompt，每 prompt 4 个采样），
            评测是同一提示、同一答案抽取的贪心解码，64 道 held-out 题。数字是单次运行的结果，不是生产结论。
          </p>
          <table className="tbl">
            <thead><tr><th>轮次</th><th>准确率</th><th>格式率</th></tr></thead>
            <tbody>
              <tr><td>基线 <span className="mono">Qwen3-1.7B</span></td><td>0.859（55/64）</td><td>1.000</td></tr>
              <tr><td>GRPO 训练后（LoRA adapter）</td><td>0.828（53/64）</td><td>1.000</td></tr>
            </tbody>
          </table>
          <p className="page-intro">
            差值 −3.12 个点，修好 5 题、弄坏 7 题；n=64 时 1 题就是 1.56 个点，所以在噪声范围内，
            没有证明提升，也没有证明变差。基线本来就高、题太简单，多数分组奖励没有方差可学。
            训练 24 步用了 641 秒。复现命令（在 <code>rl-demo/</code> 里）：
          </p>
          <pre>{'uv sync\nuv run python eval.py --num-examples 64 --output outputs/eval-base.json\nuv run python train_grpo.py --num-prompts 128 --max-steps 24 --output-dir outputs/grpo-run1\nuv run python eval.py --adapter outputs/grpo-run1 --num-examples 64 --output outputs/eval-trained.json'}</pre>
        </section>

        <section className="card">
          <h3><Icon name="check" />端到端 Eval 结果（K8s，wombatd）</h3>
          <p className="page-intro">
            完整链路评测跑真模型、真 Postgres、真 wombatd HTTP 服务、真工具，最后删 Pod 验持久化，
            LLM 裁判（gemma4:31b，两个臂用同一个裁判）。最近一次更正后的完整运行：
          </p>
          <table className="tbl">
            <thead><tr><th>模型</th><th>规则通过</th><th>裁判通过</th><th>裁判平均</th></tr></thead>
            <tbody>
              <tr><td className="mono">gemma4:31b</td><td>3/3</td><td>2/3</td><td>3.42</td></tr>
              <tr><td className="mono">qwen3:32b</td><td>3/3</td><td>2/3</td><td>3.42</td></tr>
            </tbody>
          </table>
          <p className="page-intro">
            规则 6/6 通过，含计时器跟进和 Pod 删除后会话仍在；两个模型在审批任务上裁判只给 0.25 分，
            但规则证据（读回的标记字符串）是对的，以规则为准。CronJob 每周日 03:00（Asia/Shanghai）自动跑，
            手动触发：<code>kubectl create job --from=cronjob/wombat-eval &lt;名字&gt; -n wombat</code>。
          </p>
        </section>

        <section className="card">
          <h3><Icon name="layers" />SFT 冷启动：老师轨迹 → 学生</h3>
          <p className="page-intro">
            “老师/学生”是蒸馏和 SFT 的说法，GRPO 不这么叫：GRPO 里是策略模型、参考模型和奖励。“老师”在这里指
            <code>gemma4:31b</code>，“学生”指 <code>Qwen3-1.7B</code>。
          </p>
          <p className="page-intro">
            老师经本地 wombatd、Full Access 会话跑了 5 次任务，5/5 通过独立重验（quicksort 重编重跑 + held-out 数字，
            <code>file-compile</code> 重跑验 5050）。转成 27 个按 assistant 回合切分的 SFT 例子：观测只进 prompt、不进 loss，
            老师轨迹里的绝对路径和 <code>exec_dir</code> 已归一化。训练用 LoRA，21 步、93 秒，loss 从 4.27 降到 1.01，
            合并成 F32 后经 Ollama 上线为 <code>wombat-sft:1.7b</code>（Qwen 模板，工具调用冒烟通过）。
          </p>
          <table className="tbl">
            <thead><tr><th>评测面</th><th>基线</th><th>SFT 学生</th></tr></thead>
            <tbody>
              <tr><td>Python 环境，4 变体</td><td>1/4 通过，平均奖励 0.24</td><td>1/4 通过，平均奖励 0.23</td></tr>
              <tr><td>Wombat，quicksort，Full Access</td><td>规则通过*，裁判 0</td><td>规则不通过，裁判 0</td></tr>
            </tbody>
          </table>
          <p className="page-intro">
            * 基线那个“规则通过”是字符串匹配的假象：0 次工具调用、没建文件。学生用了 7 次工具调用，但同样没产出文件。
            数据太小（5 条轨迹、27 个例子、1 个任务家族），测不出提升，也测不出退化——只能说这次 SFT 没有可测的变化。
            K8s 里的默认模型仍然是 <code>gemma4:31b</code>，SFT 模型没有上线为默认。
          </p>
        </section>

        <section className="card">
          <h3><Icon name="alert" />还缺什么</h3>
          <ul className="rl-steps">
            <li><b>训练器不在 wombat 里</b><span>权重更新、优势计算、KL 约束在外部训练器（verl、TRL、TBR）里完成，wombat 只提供采样和奖励。</span></li>
            <li><b>在线采样器</b><span>需要高吞吐、异步、可同步权重的采样端；现在的 rollout 是小规模串行采样。</span></li>
            <li><b>GPU 与更难的任务</b><span>32B 的 RL 训练要 GPU 集群；演示用的题太简单，需要更难的任务集才有学习信号。</span></li>
            <li><b>过程奖励与防作弊</b><span>现在只有结果奖励；要防模型钻 verifier 空子，还需要过程信号、held-out 评测和人工审计。</span></li>
          </ul>
        </section>
      </div>
    </div>
  )
}
