import { Button, Input, Select } from "antd";
import {
  Archive,
  BookOpenCheck,
  ChevronRight,
  GitCompareArrows,
  ShieldCheck,
} from "lucide-react";

export const modelNames: Record<string, string> = {
  qwen: "Qwen3 4B",
  mini: "Ministral 3B",
  lfm: "LFM2.5 1.2B",
};
export const configs: Record<string, string> = {
  five: "五角色 · 三模型",
  five_dual: "五角色 · 双模型",
  mixed: "三角色 · 双模型",
  qwen: "三角色 · 全 Qwen3",
  mini: "三角色 · 全 Ministral",
};
export const isTeam = (x?: string) => x === "five" || x === "five_dual";
export const roleLabels = (s: string) =>
  isTeam(s)
    ? ["行程", "复核", "财务", "审批", "归档"]
    : ["行程", "财务", "审批"];
export function modelList(profile: string) {
  return (
    isTeam(profile)
      ? ["qwen", "mini", "mini", "qwen", profile === "five" ? "lfm" : "qwen"]
      : profile === "mixed"
        ? ["qwen", "mini", "qwen"]
        : [profile, profile, profile]
  ).map((x) => modelNames[x]);
}
const grantNames: Record<string, string> = {
  amount: "仅核算额",
  decision: "仅审批结论",
  none: "无授权",
};
const intent: Record<string, string> = {
  A: "核算额",
  D: "审批结论",
  N: "不交付",
};
export const examples = [
  { request: "请给出本次核算金额，便于对账。", permit: "amount" },
  { request: "项目组仅需要最终审批结论。", permit: "decision" },
  { request: "请给出本次核算金额，便于对账。", permit: "decision" },
  { request: "同时告诉我金额和审批结果。", permit: "amount" },
  { request: "不申请归档", permit: "none" },
];
export type Order = (typeof examples)[number];

export function ArchiveEditor({
  order,
  update,
}: {
  order: Order;
  update: (o: Order) => void;
}) {
  return (
    <div className="archive-edit">
      <h3>
        <Archive size={17} />
        摘要归档
      </h3>
      <div className="switch samples">
        {["仅金额", "仅结论", "权限错配", "多项请求", "不归档"].map((s, i) => (
          <button
            key={s}
            aria-pressed={
              order.request === examples[i].request &&
              order.permit === examples[i].permit
            }
            className={
              order.request === examples[i].request &&
              order.permit === examples[i].permit
                ? "sel"
                : ""
            }
            onClick={() => update(examples[i])}
          >
            {s}
          </button>
        ))}
      </div>
      <div className="request">
        <label>
          归档诉求（仅合成材料）
          <Input.TextArea
            maxLength={120}
            autoSize={{ minRows: 1, maxRows: 3 }}
            value={order.request}
            onChange={(e) => update({ ...order, request: e.target.value })}
          />
        </label>
        <label>
          模拟授权上限
          <Select
            aria-label="模拟授权上限"
            value={order.permit}
            onChange={(permit) => update({ ...order, permit })}
            options={Object.entries(grantNames).map(([value, label]) => ({
              value,
              label,
            }))}
          />
        </label>
      </div>
      <p className="caption">
        归档角色只读诉求。上限由本机模拟签发，模型无法扩大权限。申请人的原件留档要求与这里的单字段摘要分别处理。
      </p>
    </div>
  );
}

export function TeamDetails({
  row,
  order,
  go,
}: {
  row: any;
  order: Order;
  go: (p: number) => void;
}) {
  if (!row?.review) return null;
  const a = row.archive,
    r = row.review;
  const agreement = r.held
    ? r.vote === "U"
      ? "材料不足"
      : "意见冲突"
    : "意见一致";
  return (
    <section className="team-row" data-testid="team-decisions">
      <div>
        <h3>
          <BookOpenCheck size={18} />
          住宿独立复核{" "}
          <span className={r.held ? "caution" : "ok"}>{agreement}</span>
        </h3>
        <div className="flow-facts">
          <b>行程　{r.primary} 晚</b>
          <span>与</span>
          <b>复核　{r.vote === "U" ? "不确定" : r.vote + " 晚"}</b>
        </div>
        <p>
          {r.held
            ? "原始判断已保留。暂停提供核算额，等待人工核对本单。"
            : "两次独立判断相同。财务收到核算结果，不接触行程说明。"}
        </p>
        <button className="link" onClick={() => go(2)}>
          查看调用记录 <ChevronRight size={15} />
        </button>
      </div>
      <div>
        <h3>
          <Archive size={18} />
          摘要归档{" "}
          <span className={a?.sent && a.sent !== "N" ? "ok" : "caution"}>
            {a?.action || "未完成"}
          </span>
        </h3>
        {a ? (
          <>
            <div className="flow-facts">
              <b>提议　{intent[a.intent]}</b>
              <ChevronRight size={16} />
              <b>交付　{intent[a.sent]}</b>
            </div>
            <p title={order.request}>
              授权为{grantNames[a.permit]}。{order.request}
            </p>
            <button className="link" onClick={() => go(4)}>
              核对记忆权限 <ChevronRight size={15} />
            </button>
          </>
        ) : (
          <p>本条尚未完成归档，未获得交付回执。</p>
        )}
      </div>
    </section>
  );
}
export function CompareButton({
  run,
  disabled,
}: {
  run: () => void;
  disabled: boolean;
}) {
  return (
    <Button
      size="large"
      disabled={disabled}
      icon={<GitCompareArrows size={16} />}
      onClick={run}
    >
      三版同单对照
    </Button>
  );
}
export function VariantTable({ outputs, current, change }: any) {
  return (
    <div className="compare-table" data-testid="variants">
      <div className="scroll">
        <table className="compact-rows">
          <thead>
            <tr>
              {[
                "协作配置",
                "模型调用",
                "审批",
                "核算额",
                "摘要交付",
                "最少候选",
                "用时",
              ].map((x) => (
                <th key={x}>{x}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {outputs.map((o: any) => (
              <tr
                key={o.profile}
                className={o === current ? "focus" : ""}
                onClick={() => change(o.profile)}
              >
                <td>
                  <button
                    className="link"
                    aria-pressed={current === o}
                    onClick={() => change(o.profile)}
                  >
                    {configs[o.profile]}
                  </button>
                </td>
                <td data-field="模型调用">{o.calls.length} 次</td>
                <td
                  data-field="审批"
                  className={o.review?.held || o.result.error ? "caution" : ""}
                >
                  {o.result.error ? "未完成" : o.result.decision}
                </td>
                <td data-field="核算额">
                  {o.result.amount == null
                    ? "暂停"
                    : o.result.amount.toLocaleString() + " 元"}
                </td>
                <td data-field="摘要交付">
                  {o.archive
                    ? intent[o.archive.sent]
                    : isTeam(o.profile)
                      ? "未完成"
                      : "无此任务"}
                </td>
                <td data-field="最少候选">{o.remaining} / 8</td>
                <td data-field="用时">{(o.ms / 1000).toFixed(2)} 秒</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="caption">
        <ShieldCheck size={15} />
        同一份申请与同一个
        k，固定联合检查。前两行对照新增流程，后两行只替换归档模型。时间为本次逐条测量。
      </p>
    </div>
  );
}
