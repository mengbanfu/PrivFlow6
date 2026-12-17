import { useEffect, useMemo, useState } from "react";
import { Select } from "antd";
import {
  BookOpenCheck,
  Cpu,
  LineChart,
  Scale,
  ShieldCheck,
} from "lucide-react";
import {
  Pill,
  Title,
  Download,
  DownloadRaw,
  Empty,
  Switch,
  runLabels,
  num,
  pct,
  duration,
} from "./LabShared";

const metrics: Record<string, { title: string; hint: string }> = {
  loss: {
    title: "训练损失",
    hint: "DPO 的损失比较选项相对冻结参考的变化。SFT 仅计算正确回答的负对数似然，两者量纲不宜直接比较。",
  },
  margin: {
    title: "奖励差",
    hint: "β 乘以偏好回答与非偏好回答的对数优势变化。正值代表朝标注方向移动，原始选择仍可能错误。",
  },
  pref_accuracy: {
    title: "偏好准确率",
    hint: "比较 Y 和 N 两条完整动作序列的 log p，选择与人工规则标签一致才计对。",
  },
  reward_accuracy: {
    title: "奖励方向正确率",
    hint: "相对参考概率的奖励差大于零才计对。打平按未胜出处理，所以初始值为零。",
  },
  learning_rate: {
    title: "学习率",
    hint: "先线性预热，然后按余弦下降到峰值的十分之一。这条线从实际优化器日志读取。",
  },
  grad_norm: {
    title: "梯度范数",
    hint: "按步记录梯度裁剪前的总范数。训练器在优化前把可训练参数的梯度总范数限制为 1。",
  },
};
function Chart({ run, field }: { run: any; field: string }) {
  const { steps, val } = run;
  const [pick, move] = useState(-1),
    [windowWidth, win] = useState("20");
  const values = steps.map((x: any) => x[field]) as number[];
  const selected =
    values.length === 0
      ? -1
      : pick < 0
        ? values.length - 1
        : Math.min(pick, values.length - 1);
  const score = (x: any) =>
    x == null
      ? "—"
      : field === "learning_rate"
        ? Number(x).toExponential(2)
        : field.includes("accuracy")
          ? pct(x)
          : num(x, 4);
  const points = val.filter(
    (x: any) => typeof x[field] === "number" && x.step <= steps.length,
  );
  if (values.length === 0)
    return <Empty text="当前日志尚未包含完成的优化步。" />;
  const avg = values.map((_, i) => {
    const a = values.slice(Math.max(0, i - Number(windowWidth) + 1), i + 1);
    return a.reduce((x: number, y: number) => x + y, 0) / a.length;
  });
  const all = [...values, ...points.map((q: any) => q[field])];
  const lo = field.includes("accuracy") ? 0 : Math.min(0, ...all),
    hi = field.includes("accuracy") ? 1 : Math.max(0, ...all) * 1.06 || 1;
  const X = (step: number) => 84 + (step / Math.max(1, steps.length)) * 800;
  const Y = (v: number) => 238 - (214 * (v - lo)) / (hi - lo);
  const line = (vals: number[]) =>
    vals
      .map(
        (val, i) =>
          (i ? "L" : "M") + X(i + 1).toFixed(2) + " " + Y(val).toFixed(2),
      )
      .join(" ");
  const label = metrics[field].title;
  return (
    <>
      <div className="lab-section-title">
        <h2>
          <LineChart size={19} />
          {label}
        </h2>
        <Switch
          label="平滑窗口"
          value={windowWidth}
          change={win}
          items={[
            ["1", "原始步"],
            ["20", "20 步均值"],
            ["50", "50 步均值"],
          ]}
        />
      </div>
      <div className="lab-legend">
        <span
          style={{ color: windowWidth === "1" ? "#075f55" : undefined }}
          className={windowWidth === "1" ? "" : "raw-line"}
        >
          逐步训练
        </span>
        {windowWidth !== "1" && <span>向前 {windowWidth} 步均值</span>}
        {!!points.length && <span className="validation">验证集实测点</span>}
      </div>
      <div className="lab-plot">
        <svg
          viewBox="0 0 908 276"
          role="img"
          aria-label={label + "，横轴为已完成优化步"}
          onPointerMove={(ev) => {
            if (ev.pointerType !== "mouse") return;
            const rect = ev.currentTarget.getBoundingClientRect();
            move(
              Math.max(
                0,
                Math.round(
                  ((((ev.clientX - rect.left) / rect.width) * 908 - 84) / 800) *
                    steps.length,
                ) - 1,
              ),
            );
          }}
        >
          {[0, 1, 2, 3, 4].map((i) => {
            const value = lo + (i * (hi - lo)) / 4;
            return (
              <g key={i}>
                <line
                  x1={84}
                  x2={884}
                  y1={Y(value)}
                  y2={Y(value)}
                  stroke="#dce6eb"
                  strokeDasharray={i ? "4 4" : ""}
                />
                <text x={73} textAnchor="end" y={Y(value) + 5}>
                  {score(value)}
                </text>
              </g>
            );
          })}
          {[0, 1, 2, 3, 4, 5].map((i) => {
            const step = Math.round((i * steps.length) / 5);
            return (
              <text key={i} x={X(step)} y={261} textAnchor="middle">
                {step}
              </text>
            );
          })}
          <path
            fill="none"
            d={line(values)}
            stroke={windowWidth === "1" ? "#08776b" : "#bdcbd6"}
            strokeWidth={windowWidth === "1" ? 1.8 : 1.05}
          />
          {windowWidth !== "1" && (
            <path
              fill="none"
              d={line(avg)}
              stroke="#08776b"
              strokeLinejoin="round"
              strokeWidth={2.35}
            />
          )}
          <line
            x1={X(selected + 1)}
            x2={X(selected + 1)}
            y1={18}
            y2={238}
            stroke="#45657a"
            strokeDasharray="3 2"
          />
          <circle
            cx={X(selected + 1)}
            cy={Y(values[selected])}
            r={4}
            fill="#163b48"
          />
          {points.map((x: any) => (
            <g key={x.step}>
              <title>{"验证步 " + x.step + "　" + score(x[field])}</title>
              <circle
                cx={X(x.step)}
                cy={Y(x[field])}
                r={6}
                stroke="#fff"
                strokeWidth="2.5"
                fill="#cc6d24"
              />
            </g>
          ))}
        </svg>
      </div>
      <div className="lab-slider">
        <b>第 {selected + 1} 步</b>
        <input
          type="range"
          min={1}
          max={values.length}
          value={selected + 1}
          aria-label="查看指定优化步"
          onChange={(e) => move(+e.target.value - 1)}
        />
        <span>
          原值 <b>{score(values[selected])}</b>
        </span>
        <span>
          均值 <b>{score(avg[selected])}</b>
        </span>
      </div>
      <p className="lab-copy">
        {metrics[field].hint} 横轴从 0
        到最后一个已记录的优化步。均值只使用当前及之前的实际点。
      </p>
      <DownloadRaw
        title="该步原始优化器记录"
        name={run.name + "_step_" + (selected + 1)}
        data={steps[selected]}
      />
    </>
  );
}
export default function Training({ data }: any) {
  const [name, select] = useState("dpo"),
    [field, metric] = useState("loss");
  const run = data.training.find((r: any) => r.name === name);
  if (!run) return <Empty text="当前未找到已记录的训练。" />;
  const { summary: s, params: p, steps, val, cfg: c, reload } = run;
  const progress = steps.length / run.total;
  return (
    <>
      <Title
        title="隐私偏好训练中心"
        tag={<Pill>已记录的训练日志</Pill>}
        desc="在本机读取每个优化步与验证点。浏览页面不会触发训练或修改权重。"
        actions={
          <Select
            aria-label="选择训练实验"
            style={{ width: 182 }}
            value={name}
            onChange={select}
            options={data.training.map((x: any) => ({
              label: runLabels[x.name] || x.name,
              value: x.name,
            }))}
          />
        }
      />
      <section className="lab-training-summary">
        <div className="lab-section-title">
          <h2>
            <Cpu size={19} />
            Qwen3-1.7B　
            <small>
              {c.quantization} · BF16 · {c.objective.toUpperCase()}
            </small>
          </h2>
          <Pill type={s.finished_utc ? "secure" : "saved"}>
            {s.finished_utc ? "训练结束" : "未完成的日志快照"}
          </Pill>
        </div>
        <div className="lab-stat-line">
          <div>
            <span>优化步</span>
            <strong>
              {steps.length} / {run.total}
            </strong>
            <div className="lab-meter">
              <div style={{ width: pct(progress, 2) }} />
            </div>
          </div>
          <div>
            <span>训练 / 验证</span>
            <strong>
              {num(c.examples)} / {num(c.validation)}
            </strong>
            <small>
              {c.epochs} 轮 · 每步 {c.batch_size * c.grad_accum} 对
            </small>
          </div>
          <div>
            <span>可训练参数</span>
            <strong>{num(p.trainable)}</strong>
            <small>
              {pct(p.trainable_fraction, 4)} · {p.lora_modules} 个投影
            </small>
          </div>
          <div>
            <span>训练进程计时</span>
            <strong>{duration(s.elapsed_s)}</strong>
            <small>优化循环 {duration(s.train_s)}</small>
          </div>
          <div>
            <span>峰值显存 · 进程</span>
            <strong>{num(s.full_peak_allocated_MiB, 1)} MiB</strong>
            <small>含加载与掩码核查</small>
          </div>
        </div>
      </section>
      <div className="lab-chart-grid">
        <section>
          <Switch
            label="选择训练指标"
            value={field}
            change={metric}
            items={Object.entries(metrics).map(([k, v]) => [k, v.title])}
          />
          <Chart key={name + "_" + field} run={run} field={field} />
        </section>
        <section className="lab-config">
          <h2>
            <Scale size={18} />
            适配器与参考策略
          </h2>
          <dl>
            {[
              ["训练方式", "QLoRA + " + c.objective.toUpperCase()],
              ["基础权重", c.initial ? "SFT 初始化" : "冻结原始底座"],
              ["LoRA r / α", c.rank + " / " + c.alpha],
              ["Dropout", c.dropout],
              ["目标层", c.targets.map((t: string) => t[0]).join("、")],
              ["峰值学习率", c.lr.toExponential(1)],
              ["β", c.objective === "dpo" ? c.beta : "仅诊断"],
              ["微批 × 累积", c.batch_size + " × " + c.grad_accum],
              ["随机种子", c.seed],
              ["验证最优步", s.best?.step ?? "待选"],
              [
                "重载核查",
                reload.n
                  ? reload.mismatch_choices + " / " + reload.n + " 不一致"
                  : "待执行",
              ],
            ].map(([k, v]) => (
              <div key={k}>
                <dt>{k}</dt>
                <dd>{v}</dd>
              </div>
            ))}
          </dl>
          <Download data={c} name={name + "_config"}>
            训练配置
          </Download>
        </section>
      </div>
      <section>
        <div className="lab-section-title">
          <h2>
            <BookOpenCheck size={19} />
            验证与保存
          </h2>
          <Download
            name={name + "_full_steps"}
            data={{ steps, val, summary: s }}
          >
            导出逐步日志
          </Download>
        </div>
        <div className="lab-table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th>优化步</th>
                <th>验证损失</th>
                <th>奖励差</th>
                <th>偏好准确率</th>
                <th>奖励方向正确率</th>
                <th>偏好 log p</th>
                <th>非偏好 log p</th>
              </tr>
            </thead>
            <tbody>
              {val.map((r: any) => (
                <tr
                  key={r.step}
                  className={r.step === s.best?.step ? "featured" : ""}
                >
                  <th>
                    {r.step === 0 ? "初始" : r.step}
                    {r.step === s.best?.step ? " · 已发布" : ""}
                  </th>
                  <td>{num(r.loss, 4)}</td>
                  <td>{num(r.margin, 4)}</td>
                  <td>{pct(r.pref_accuracy)}</td>
                  <td>{pct(r.reward_accuracy)}</td>
                  <td>{num(r.chosen_logp, 3)}</td>
                  <td>{num(r.rejected_logp, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="lab-copy">
          按照更新后的检查点中本路线验证损失的最低值选择。第 0
          步是未更新的对照。SFT 的奖励差仅用于观察，不参与优化。
        </p>
        <DownloadRaw
          title="训练摘要、独立重载检查与文件指纹"
          data={{ summary: s, reload, logs_sha: run.logs_sha }}
          name={name + "_verification"}
        />
      </section>
    </>
  );
}
