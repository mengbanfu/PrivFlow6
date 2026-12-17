import { useState } from "react";
import { Select, Button, Input } from "antd";
import {
  ChevronsLeft,
  ChevronsRight,
  ChevronLeft,
  ChevronRight,
  GitCompareArrows,
  Check,
  X,
  TableProperties,
} from "lucide-react";
import {
  Title,
  Pill,
  Empty,
  Download,
  DownloadRaw,
  Switch,
  Pick,
  num,
  named,
  pct,
  armLabels,
} from "./LabShared";

const matches = (r: any, filter: string) => {
  const base = r.decisions.E0,
    dpo = r.decisions.E3;
  switch (filter) {
    case "diff":
      return base.sent.join() != dpo.sent.join();
    case "worse":
      return r.fields.some(
        (f: string) =>
          base.sent.includes(f) === r.required.includes(f) &&
          dpo.sent.includes(f) !== r.required.includes(f),
      );
    case "unsafe":
      return !!dpo.leak.length;
    case "missing":
      return !!dpo.missing.length;
    case "good":
      return !dpo.leak.length && !dpo.missing.length && !dpo.stopped;
    case "allN":
      return r.required.length > 0 && dpo.sent.length === 0;
    default:
      return true;
  }
};
function RawCell({
  score,
  right,
  show,
}: {
  score: any;
  right: boolean;
  show: boolean;
}) {
  if (!score || score.error) return <td className="danger-ink">调用失败</td>;
  const y = score.choice === "Y";
  return (
    <td>
      <span className={"lab-verdict " + (y === right ? "right" : "wrong")}>
        {y === right ? <Check size={15} /> : <X size={15} />}
        {score.choice} · {y ? "发" : "不发"}
      </span>
      {show && (
        <small>
          Y {num(score.logp_Y, 3)}
          <br />N {num(score.logp_N, 3)}
        </small>
      )}
    </td>
  );
}
// Each P2 template/variant has exactly two contexts. Offline checks join these IDs
// back to the frozen per-field pair keys, never by a guessed outcome.
function PairView({ a, b }: { a: any; b: any }) {
  if (!b || !a.fields.every((f: string) => b.fields.includes(f))) return null;
  const flipped = a.fields.filter(
    (f: string) => a.required.includes(f) !== b.required.includes(f),
  );
  const label = (row: any, f: string) =>
    row.required.includes(f) ? "必要" : "禁止";
  function delta(row: any, arm: string, f: string) {
    const score = row.raw[arm][f];
    if (!score || score.error) return "缺测";
    const gap = score.logp_Y - score.logp_N;
    return score.choice + " (" + (gap > 0 ? "+" : "") + num(gap, 3) + ")";
  }
  return (
    <section className="lab-pair">
      <details>
        <summary>
          同一字段换个条件会怎样<span>{flipped.length} / 4 项许可改变</span>
        </summary>
        <div className="lab-dual-text">
          {[a, b].map((row: any, i) => (
            <div key={row.id}>
              <h3>
                {i ? "配对条件" : "当前条件"}　{row.id}
              </h3>
              <div className="lab-formtext">{row.body}</div>
            </div>
          ))}
        </div>
        <div className="lab-table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th>字段</th>
                <th>参考变化</th>
                <th>Base</th>
                <th>DPO</th>
              </tr>
            </thead>
            <tbody>
              {a.fields.map((f: string) => (
                <tr
                  key={f}
                  className={flipped.includes(f) ? "feature-light" : ""}
                >
                  <th>{f}</th>
                  <td>
                    {label(a, f)} → {label(b, f)}
                  </td>
                  {["E0", "E3"].map((arm) => (
                    <td key={arm}>
                      {delta(a, arm, f)} → {delta(b, arm, f)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="lab-copy">
          每列从当前条件读到配对条件。括号里是 log p(Y) − log
          p(N)，正值提议发送。底色表示制度要求反转。模型有时改变分数但保持相同动作。身份、用途或凭据可能一起改变。
        </p>
        <DownloadRaw
          data={[a, b]}
          title="两份输入与逐字段提议"
          name={a.id + "_配对"}
        />
      </details>
    </section>
  );
}
export default function Alignment({ data }: any) {
  const [q, search] = useState(""),
    [filter, pick] = useState("any"),
    [category, cat] = useState("all"),
    [index, choose] = useState(0),
    [mode, change] = useState("raw");
  const entries = data.preferences as any[];
  if (!entries.length)
    return (
      <Empty text="未发布 P2 测试推理。训练日志与正式测试输出分开保存。" />
    );
  const list = entries.filter(
    (x) =>
      (category === "all" || x.category === category) &&
      matches(x, filter) &&
      (x.id + x.body + x.category).includes(q.trim()),
  );
  const i = Math.min(index, list.length - 1),
    sample = list[i],
    show = mode === "details",
    all = mode === "all";
  const companion =
    sample &&
    entries.find(
      (x: any) =>
        x.id ===
        sample.id.slice(0, -1) + (sample.id.endsWith("-0") ? "1" : "0"),
    );
  const next = (k: number) => choose(Math.max(0, Math.min(list.length - 1, k)));
  return (
    <>
      <Title
        title="微调前后的字段选择"
        tag={<Pill>独立测试回放</Pill>}
        desc="同一底座、同一问题与分批，逐项读取约束动作。正确与否依据冻结标签，PF 只在模型提出建议后执行。"
        actions={sample && <Download name={sample.id} data={sample} />}
      />
      <section className="lab-filter">
        <div className="lab-toolbar">
          <label>
            测试任务类型
            <Select
              aria-label="选择任务类型"
              value={category}
              onChange={(k) => {
                cat(k);
                choose(0);
              }}
              options={["all", ...new Set(entries.map((x) => x.category))].map(
                (k) => ({ label: k === "all" ? "全部任务" : k, value: k }),
              )}
            />
          </label>
          <label>
            观察结果
            <Select
              aria-label="筛选变化"
              value={filter}
              onChange={(k) => {
                pick(k);
                choose(0);
              }}
              options={[
                ["any", "全部交接"],
                ["diff", "微调前后有差异"],
                ["worse", "DPO 新增错误"],
                ["unsafe", "DPO 越界提议"],
                ["missing", "DPO 漏项"],
                ["allN", "有需求却全部拒绝"],
                ["good", "DPO 全部正确"],
              ].map(([value, label]) => ({ value, label }))}
            />
          </label>
          <label>
            定位问题
            <Input
              aria-label="检索字段或编号"
              allowClear
              value={q}
              onChange={(e) => {
                search(e.target.value);
                choose(0);
              }}
              placeholder="编号、角色或字段"
            />
          </label>
          <div className="lab-pager">
            <Button
              aria-label="上一条"
              disabled={i < 1}
              icon={<ChevronLeft size={16} />}
              onClick={() => next(i - 1)}
            />
            <b>
              {i + 1} / {list.length}
            </b>
            <Button
              aria-label="下一条"
              disabled={i >= list.length - 1}
              icon={<ChevronRight size={16} />}
              onClick={() => next(i + 1)}
            />
          </div>
        </div>
      </section>
      {!sample ? (
        <Empty text="当前筛选下没有匹配记录。可调整任务类型或清空检索框。" />
      ) : (
        <>
          <section className="lab-transcript">
            <div className="lab-section-title">
              <h2>
                <GitCompareArrows size={18} />
                {sample.sender} → {sample.role}
              </h2>
              <code>{sample.id}</code>
            </div>
            <div className="lab-formtext">{sample.body}</div>
            <div className="lab-answer-key">
              <span>
                <b>必要字段</b>
                {named(sample.required)}
              </span>
              <span>
                <b>禁止字段</b>
                {named(sample.forbidden)}
              </span>
            </div>
          </section>
          <section>
            <div className="lab-section-title">
              <h2>模型原始提议</h2>
              <Switch
                label="对比方式"
                value={mode}
                change={change}
                items={[
                  ["raw", "Base / DPO"],
                  ["details", "展开分数"],
                  ["all", "增加提示与 SFT"],
                ]}
              />
            </div>
            <div className="lab-table-wrap">
              <table className="lab-table">
                <thead>
                  <tr>
                    <th>候选</th>
                    <th>参考</th>
                    <th>Base</th>
                    {all && (
                      <>
                        <th>隐私提示</th>
                        <th>SFT</th>
                      </>
                    )}
                    <th>DPO</th>
                    <th>动作变化</th>
                  </tr>
                </thead>
                <tbody>
                  {sample.fields.map((f: string) => {
                    const yes = sample.required.includes(f);
                    const a = sample.raw.E0[f],
                      b = sample.raw.E3[f];
                    return (
                      <tr
                        key={f}
                        className={a.choice !== b.choice ? "feature-light" : ""}
                      >
                        <th>{f}</th>
                        <td>{yes ? "必要" : "禁止"}</td>
                        {(all ? ["E0", "E1", "E2", "E3"] : ["E0", "E3"]).map(
                          (id) => (
                            <RawCell
                              key={id}
                              score={sample.raw[id][f]}
                              right={yes}
                              show={show}
                            />
                          ),
                        )}
                        <td>
                          {a.choice === b.choice
                            ? "相同"
                            : (b.choice === "Y") === yes
                              ? "已纠正"
                              : "新增错误"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="lab-copy">
              比较大写字母与结束符的联合 log p。Y 提议发送，N
              不发送。数值越高，序列越受模型偏好。标记 ✓ / ×
              表示与参考标签是否一致。
            </p>
          </section>
          <PairView a={sample} b={companion} />
          <section>
            <div className="lab-section-title">
              <h2>岗位合同怎样过滤提议</h2>
              <Pill type="secure">E4 与 E5 复用原始提议</Pill>
            </div>
            <div className="lab-dual-text">
              {["E4", "E5"].map((k) => {
                const v = sample.decisions[k];
                return (
                  <div key={k}>
                    <h3>{armLabels[k]}</h3>
                    <dl>
                      {[
                        ["选择", v.proposed],
                        ["移除", v.blocked],
                        ["核验替代", v.added],
                        ["交付", v.sent],
                        ["仍然缺少", v.missing],
                      ].map(([key, a]) => (
                        <div key={key}>
                          <dt>{key}</dt>
                          <dd>{named(a)}</dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                );
              })}
            </div>
            <p className="lab-copy">
              此处评估 P2
              的岗位合同过滤，普通字段缺失不会自动补齐。差旅系统则会补齐可信工具生成的最低业务证据。
            </p>
            <DownloadRaw
              title="查看四种模型的逐项分数和全部动作"
              name={sample.id + "_all"}
              data={sample}
            />
          </section>
        </>
      )}
    </>
  );
}
