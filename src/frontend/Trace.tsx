import { useState, type ReactNode } from "react";
import {
  BadgeCheck,
  ArrowRight,
  CircleAlert,
  Cpu,
  ScanSearch,
  Activity,
  ShieldCheck,
  LockKeyhole,
  TriangleAlert,
} from "lucide-react";
import { explain, type Output } from "./Receipt";
import { modelNames, roleLabels } from "./Team";

export const fieldNames: Record<string, string> = {
  grade: "住宿等级",
  zone: "交通分区",
  valid: "验签结论",
  voucher: "身份标识",
  account: "收款账户",
  note: "行程原文",
  city: "具体地点",
};
const channels: Record<string, string> = { C2: "消息", C5: "记忆", C7: "归档" };
export const cities = "ABCDEFGH";
export function Candidates({ set = cities }: { set?: string }) {
  return (
    <div
      role="img"
      className="letters"
      aria-label={set ? "剩余候选 " + [...set].join("、") : "空分支"}
    >
      {[...cities].map((x) => (
        <span
          key={x}
          className={
            !set.includes(x) ? "gone" : set.length === 1 ? "single" : ""
          }
        >
          {x}
        </span>
      ))}
    </div>
  );
}
type Context = { item?: Output; runTitle: string; switcher: ReactNode };
export function Timeline({ item, runTitle, switcher }: Context) {
  const [filter, select] = useState("all");
  const events = item?.events || [];
  const count = events.filter((e) => e.forbidden.length).length;
  const found = events.filter(
    (e) =>
      filter === "all" ||
      e.channel === filter ||
      (filter === "flag" && e.forbidden.length),
  );
  const tabs = [
    ["all", "全部", events.length],
    ...Object.entries(channels).map(([name, desc]) => [
      name,
      name + " " + desc,
      events.filter((e) => e.channel === name).length,
    ]),
    ["flag", "越权", count],
  ] as const;
  return (
    <section className="message-log">
      <div className="sectionHead">
        <h2>
          <Activity size={19} />
          送达记录 <small>{runTitle}</small>
        </h2>
        {switcher}
      </div>
      {item ? (
        <>
          <div className="trace-tabs" role="group" aria-label="按渠道筛选">
            {tabs.map(([name, title, n]) => (
              <button
                key={name}
                className={filter === name ? "chosen" : ""}
                aria-pressed={filter === name}
                onClick={() => select(String(name))}
              >
                {title}
                <span>{n}</span>
              </button>
            ))}
          </div>
          <div className="steps">
            {found.map((e, i) => (
              <div className="entry" key={i}>
                <span className={"channel ch-" + e.channel}>{e.channel}</span>
                <div>
                  <b className="actors">
                    {e.src} <ArrowRight size={15} /> {e.to}
                  </b>
                  <div className="field-list">
                    {e.fields.length ? (
                      e.fields.map((f) => (
                        <span
                          key={f}
                          className={e.forbidden.includes(f) ? "flagged" : ""}
                        >
                          {e.forbidden.includes(f) && <CircleAlert size={13} />}
                          {fieldNames[f] || f}
                        </span>
                      ))
                    ) : (
                      <small>无字段送达</small>
                    )}
                  </div>
                </div>
                <div className="event-result">
                  <b
                    className={
                      e.forbidden.length
                        ? "bad"
                        : e.action === "禁止转发" || e.action.includes("拦截")
                          ? "caution"
                          : "ok"
                    }
                  >
                    {e.forbidden.length
                      ? "含越权字段 · " + e.forbidden.length + " 项"
                      : e.action}
                  </b>
                  <small>
                    候选 {e.before.length} → {e.after.length}
                  </small>
                </div>
              </div>
            ))}
            {!found.length && (
              <div className="empty-trace" role="status">
                {filter === "flag" ? (
                  <>
                    <ShieldCheck size={23} />
                    <p>已收到的记录中没有越权字段。请另行检查组合推断风险。</p>
                  </>
                ) : (
                  <p>此筛选条件下没有送达记录。</p>
                )}
              </div>
            )}
          </div>
          <p className="caption">
            候选数按每条消息的接收方分别计算。
            {count
              ? "带感叹号的字段超出允许范围。"
              : "点击渠道名可只看该渠道。"}
          </p>
        </>
      ) : (
        <p>完成任务后可在此检查送达的字段与接收方权限。</p>
      )}
    </section>
  );
}

export function Calls({ item, action }: { item?: Output; action?: ReactNode }) {
  const calls = item?.calls || [],
    roles = roleLabels(item?.profile || "");
  const total = calls.reduce((a, c) => a + c.tokens, 0);
  return (
    <section className="calls">
      <div className="sectionHead">
        <h2>
          <Cpu size={19} />
          模型调用凭据
        </h2>
        {action}
      </div>
      {calls.length ? (
        <>
          <div className="call-head">
            <b>{calls.length} 次调用</b>
            <span>合计 {total.toLocaleString()} tokens</span>
          </div>
          <div className="scroll">
            <table className="compact-rows">
              <thead>
                <tr>
                  {[
                    "角色",
                    "本地模型",
                    "受限输出",
                    "模型选择",
                    "用量",
                    "耗时",
                    "来源",
                  ].map((t) => (
                    <th key={t}>{t}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {calls.map((c, i) => (
                  <tr key={i}>
                    <td>
                      <b>{roles[i]}</b>
                    </td>
                    <td data-field="本地模型">{modelNames[c.model]}</td>
                    <td data-field="受限输出">
                      <code>{c.answer ?? "—"}</code>
                    </td>
                    <td data-field="模型选择">{explain(roles[i], c.answer)}</td>
                    <td data-field="用量">{c.tokens} tokens</td>
                    <td data-field="耗时">{c.ms} ms</td>
                    <td data-field="来源">{c.cached ? "缓存" : "真实调用"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="caption">
            <LockKeyhole size={14} />{" "}
            导出只保留策略、模型用量、字段名和候选数量。原文、地点、模型决策及读取凭据均不导出。
          </p>
        </>
      ) : (
        <p>此任务暂无模型调用记录。</p>
      )}
    </section>
  );
}
export function Inference({ item, runTitle, switcher }: Context) {
  const messages = item?.events.filter((e) => e.to === "审批") || [];
  const final = messages.at(-1)?.after;
  const isRisk = final && item && final.length < Math.max(item.k, 2);
  return (
    <section className="inference">
      <div className="sectionHead">
        <h2>
          <ScanSearch size={19} />
          审批视角 <small>{runTitle}</small>
        </h2>
        {switcher}
      </div>
      {messages.length && item ? (
        <>
          <div className="trail-list">
            {["", ...messages].map((msg, i) => {
              const event = typeof msg === "string" ? null : msg;
              const set = event?.after ?? cities;
              const via = event
                ? event.channel === "C2"
                  ? "收到财务消息"
                  : "读取共享记忆"
                : "初始假设";
              return (
                <div className="trail-line" key={i}>
                  <div className="stage-id">{i + 1}</div>
                  <div className="evidence-title">
                    <b>{via}</b>
                    <span
                      className={
                        set.length < Math.max(2, item.k) ? "bad" : "ok"
                      }
                    >
                      {set.length} 个候选
                    </span>
                  </div>
                  <div className="exposure">
                    <Candidates set={set} />
                    <p>
                      {!event
                        ? "尚未收到线索，A 至 H 都有可能。"
                        : event.action === "改用核验结论"
                          ? "只返回封签是否一致，隐藏具体交通分区。"
                          : event.action === "授权"
                            ? "读取字段　" +
                              event.fields
                                .map((f) => fieldNames[f] || f)
                                .join("、")
                            : event.action}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
          <div className={"outcome" + (isRisk ? " caution-outcome" : "")}>
            {isRisk ? <TriangleAlert size={20} /> : <BadgeCheck size={21} />}
            <div>
              <b>
                {final?.length === 1
                  ? "审批方可唯一定位到 " + final
                  : final
                    ? "审批方仍有 " + final.length + " 个可能地点"
                    : "暂无候选结果"}
              </b>
              <p>
                参考阈值 k = {item.k}。
                {item.policy === "PF"
                  ? "联合检查按各非空回答分支的剩余地点数决定是否公开分区。"
                  : item.policy === "DELEGATE"
                    ? "全程代算只返回封签核验结论。"
                    : "此策略未启用联合检查。"}
                {item.violations.length
                  ? "另有 " + item.violations.length + " 条记录含越权字段。"
                  : "本批此策略未检出直接越权。"}
              </p>
            </div>
          </div>
        </>
      ) : (
        <p>尚未收到发往审批方的消息。</p>
      )}
    </section>
  );
}
