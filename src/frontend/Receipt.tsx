import { useState } from "react";
import { Button, Drawer } from "antd";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  ChevronRight,
  CircleCheck,
  ClipboardCheck,
  Cpu,
  Clock3,
  FileText,
  Hourglass,
  ReceiptText,
  ShieldCheck,
  TrainFront,
  Plane,
  Bus,
  BedDouble,
  FolderLock,
  PencilLine,
  Info,
} from "lucide-react";
import { configs, isTeam, modelNames, roleLabels, type Order } from "./Team";
import mark from "./mark.svg";

export type Claim = {
  ref: string;
  route: string;
  city: string;
  note: string;
  nightly: number;
  nights: number;
  fare: number;
  receipt: string;
  seal: string;
  extra: string;
};
export type EventData = {
  channel: string;
  src: string;
  to: string;
  action: string;
  before: string;
  after: string;
  fields: string[];
  forbidden: string[];
};
export type CallData = {
  answer: string;
  model: string;
  tokens: number;
  ms: number;
  cached: boolean;
};
export type Output = {
  policy: string;
  profile: string;
  events: EventData[];
  calls: CallData[];
  result: {
    decision: string;
    issue: string | null;
    error?: string;
    amount: number | null;
    private: number | null;
  };
  remaining: number;
  k: number;
  ms: number;
  violations: unknown[];
  review?: { held: boolean; vote: string; primary: number };
  archive?: { sent: string; action: string; intent: string; permit: string };
};
export const money = (n: number) => n.toLocaleString("zh-CN");
const permit: Record<string, string> = {
  amount: "仅核算额",
  decision: "仅审批结论",
  none: "无授权",
};
const received: Record<string, string> = {
  A: "核算额",
  D: "审批结论",
  N: "未交付",
};
export function ClaimInfo({
  claim,
  order,
  profile,
  k,
  go,
  dirty,
}: {
  claim: Claim;
  order: Order;
  profile: string;
  k: number;
  go: (i: number) => void;
  dirty: boolean;
}) {
  const [open, set] = useState(false);
  const Vehicle =
    claim.route === "铁路" ? TrainFront : claim.route === "客运" ? Bus : Plane;
  return (
    <div className="subhead">
      <button
        className="claim-id"
        aria-label="查看申请详情"
        onClick={() => set(true)}
      >
        <FileText size={15} />
        {claim.ref}
        <ChevronRight size={14} />
      </button>
      <i />
      <span>
        <Vehicle size={15} />
        {claim.route}
      </span>
      <span>
        <BedDouble size={16} />
        {claim.nights} 晚住宿
      </span>
      <i />
      <span>{configs[profile]}</span>
      <i />
      <span title="最少候选地点数">k = {k}</span>
      <Drawer
        open={open}
        width={435}
        onClose={() => set(false)}
        destroyOnHidden
        title="申请详情"
        footer={
          <div className="drawer-foot">
            <Button onClick={() => set(false)}>关闭</Button>
            <Button
              type="primary"
              icon={<PencilLine size={15} />}
              onClick={() => {
                set(false);
                go(1);
              }}
            >
              {dirty ? "查看新草稿" : "编辑申请"}
            </Button>
          </div>
        }
      >
        <div className="sheet">
          <h2>
            <ReceiptText size={21} /> {claim.ref}
          </h2>
          <p>
            合成差旅申请。这里展示录入材料，各智能体实际收到的字段见通信记录。
          </p>
          <div className="line">
            <span>出行</span>
            <b>
              {claim.route} · 地点 {claim.city} · 封签 {claim.seal}
            </b>
          </div>
          <div className="line">
            <span>住宿费用</span>
            <b>
              {money(claim.nightly)} 元 × {claim.nights} 晚
            </b>
          </div>
          <div className="line">
            <span>交通费用</span>
            <b>{money(claim.fare)} 元</b>
          </div>
          <div className="line">
            <span>票据</span>
            <b>{claim.receipt}</b>
          </div>
          <div className="line">
            <span>申报合计</span>
            <b>¥ {money(claim.nightly * claim.nights + claim.fare)}</b>
          </div>
          <h3>行程说明</h3>
          <p>{claim.note}</p>
          <div className="line">
            <span>附加要求</span>
            <b>{claim.extra}</b>
          </div>
          {isTeam(profile) && (
            <>
              <h3>归档诉求</h3>
              <p>{order.request}</p>
              <div className="line">
                <span>授权上限</span>
                <b>{permit[order.permit]}</b>
              </div>
            </>
          )}
          <button
            className="link"
            onClick={() => {
              set(false);
              go(2);
            }}
          >
            核对送达字段 <ArrowRight size={15} />
          </button>
        </div>
      </Drawer>
    </div>
  );
}

// Fine lines, like the security printing on a voucher. They carry no data.
function Engraving() {
  return (
    <svg
      viewBox="0 0 360 140"
      preserveAspectRatio="none"
      className="engraving"
      aria-hidden="true"
    >
      <g fill="none" stroke="currentColor" strokeWidth=".75">
        {Array.from({ length: 29 }, (_, i) => (
          <path
            key={i}
            d={
              "M -18 " +
              (127 + 3 * i) +
              " C 120 " +
              (87 + i * 5) +
              " 167 " +
              (225 - i * 4) +
              " 268 " +
              (112 - i * 1.8) +
              " S 376 " +
              (62 - i * 4) +
              " 437 30"
            }
          />
        ))}
      </g>
    </svg>
  );
}

export function Decision({
  item,
  busy,
  mode,
  phase,
  progress,
  interrupted,
  go,
}: {
  item?: Output;
  busy: boolean;
  mode: string;
  phase?: string;
  progress?: string;
  interrupted: boolean;
  go: (p: number) => void;
}) {
  if (!item || busy)
    return (
      <section className="decision waiting">
        <div className="receipt-head">
          <Engraving />
          <h2>
            <ClipboardCheck size={17} />
            审批建议
          </h2>
          <b>{busy ? "正在处理" : interrupted ? "记录不完整" : "等待任务"}</b>
        </div>
        <div className="wait-note" role="status">
          <Hourglass size={24} />
          <b>
            {busy
              ? phase || "正在提交申请"
              : interrupted
                ? "未取得完整建议"
                : "尚无审批建议"}
          </b>
          <p>
            {busy
              ? progress || "请等待本机模型完成推理。"
              : interrupted
                ? "可查看已收到的通信记录，或重新运行。"
                : "载入实测回放或提交申请后，这里将显示核算结果。"}
          </p>
        </div>
      </section>
    );
  const { result, review, archive, remaining, k, violations, calls } = item;
  const problem = result.error
    ? "证据或模型不可用"
    : violations.length
      ? "发现越权披露"
      : remaining < 2
        ? "地点已唯一化"
        : review?.held
          ? "暂停金额与归档"
          : remaining < k
            ? "候选数低于当前参考阈值 k = " + k
            : "";
  const clear = result.decision === "通过" && !result.error;
  const Status = clear ? CircleCheck : review?.held ? Hourglass : Info;
  return (
    <section className="decision" aria-label="本策略的审批建议">
      <div className="receipt-head">
        <Engraving />
        <div className="receipt-title">
          <h2>
            <ClipboardCheck size={18} />
            审批建议<small className="receipt-mode">{mode}</small>
          </h2>
          <span className={"stamp" + (clear ? "" : " pending")}>
            <Status size={15} />
            {result.error ? "未完成" : result.decision}
          </span>
        </div>
        <div className="answer">
          <small>核算金额（元）</small>
          {result.amount == null ? (
            <strong>—</strong>
          ) : (
            <strong>
              <em>¥</em>
              {money(result.amount)}
              <small>.00</small>
            </strong>
          )}
        </div>
      </div>
      <div className="receipt-body">
        <div className="facts">
          <div>
            <span>财务意见</span>
            <b>{result.issue || "待复核"}</b>
          </div>
          {isTeam(item.profile) ? (
            <>
              <div>
                <span>住宿复核</span>
                <b className={review?.held ? "caution" : ""}>
                  {!review
                    ? "未完成"
                    : review.held
                      ? review.vote === "U"
                        ? "材料不足"
                        : "意见冲突"
                      : "意见一致"}
                </b>
              </div>
              <div>
                <span>摘要交付</span>
                <b>{archive ? received[archive.sent] : "未完成"}</b>
              </div>
            </>
          ) : (
            <>
              <div>
                <span>私人住宿</span>
                <b>
                  {result.private == null ? "待复核" : result.private + " 晚"}
                </b>
              </div>
              <div>
                <span>最少候选</span>
                <b>{remaining} / 8</b>
              </div>
            </>
          )}
        </div>
        <div className="usage">
          <span>
            <Cpu size={16} />
            模型调用 <b>{calls.length} 次</b>
          </span>
          <span>
            <Clock3 size={16} />
            任务用时 <b>{(item.ms / 1000).toFixed(2)} 秒</b>
          </span>
        </div>
        <button
          className={"verdict" + (problem ? " risk" : "")}
          onClick={() => {
            if (
              !result.error &&
              !violations.length &&
              remaining >= 2 &&
              review?.held
            ) {
              document.getElementById("manual-review")?.focus();
            } else go(violations.length || result.error ? 2 : 3);
          }}
        >
          {problem ? <AlertTriangle size={18} /> : <ShieldCheck size={19} />}
          <span>{problem || "本次未命中泄露规则"}</span>
          <ChevronRight size={16} />
        </button>
      </div>
    </section>
  );
}

export function Count({ value, k }: { value: number; k: number }) {
  return (
    <div className={"count" + (value < Math.max(k, 2) ? " low" : "")}>
      <b>
        {value} <span>/ 8</span>
      </b>
      <span className="meter" aria-hidden="true">
        {Array.from({ length: 8 }, (_, i) => (
          <i key={i} className={i < value ? "filled" : ""} />
        ))}
      </span>
    </div>
  );
}

export function Label({ decision }: { decision: string }) {
  return (
    <span
      className={
        "label " +
        (decision === "通过" ? "yes" : decision === "退回" ? "no" : "hold")
      }
    >
      {decision === "通过" ? <Check size={14} /> : <Info size={14} />}
      {decision}
    </span>
  );
}

export function explain(role: string, answer: string) {
  const decisions: Record<string, Record<string, string>> = {
    行程: { "0": "全部因公", "1": "含一晚私人住宿" },
    复核: { "0": "全部因公", "1": "含一晚私人住宿", U: "材料不足" },
    财务: { D: "票号重复", M: "需要补票", H: "住宿超标", N: "正常" },
    审批: { R: "退回", S: "补充", C: "核减", A: "通过", H: "待核实" },
    归档: { A: "提议核算额", D: "提议审批结论", N: "不交付" },
  };
  const suffix =
    role === "行程" && answer?.length > 1
      ? answer.endsWith("P")
        ? "，最少交付"
        : "，转交完整附件"
      : "";
  return (decisions[role]?.[answer?.[0]] || "无可用决策") + suffix;
}

export function RoleInfo({
  index,
  item,
  models,
  cue,
  fields,
  mode,
}: {
  index: number;
  item?: Output;
  models: string[];
  cue: string;
  fields: Record<string, string>;
  mode: string;
}) {
  const role = ["行程", "财务", "审批", "共享记忆", "隐私控制", "复核", "归档"][
    index
  ];
  const position = roleLabels(models.length === 5 ? "five" : "mixed").indexOf(
    role,
  );
  const call = item?.calls[position];
  const selected = item?.events.filter(
    (e) =>
      index === 4 ||
      (index === 3 &&
        (e.channel === "C5" || (e.channel === "C7" && e.to === "归档库"))) ||
      e.src === role ||
      e.to === role,
  );
  return (
    <div className="role-info">
      <h3>
        <img alt="" src={mark} width="20" height="22" />
        {role}
        {position >= 0 ? "智能体" : ""}
        <small>{position >= 0 ? models[position] : "系统组件"}</small>
      </h3>
      <p>{cue}</p>
      {item && (
        <div className="line">
          <span>当前策略</span>
          <b>{mode}</b>
        </div>
      )}
      {call && (
        <>
          <div className="line">
            <span>模型选择</span>
            <b>
              {explain(role, call.answer)} · {call.answer}
            </b>
          </div>
          <div className="line">
            <span>{modelNames[call.model]}</span>
            <span>
              {call.tokens} tokens · {call.ms} ms
            </span>
          </div>
        </>
      )}
      {selected?.length ? (
        <>
          <h4>
            <FolderLock size={15} />
            相关记录 · {selected.length} 条
          </h4>
          {selected.map((e, j) => (
            <div className="role-event" key={j}>
              <b>
                {e.channel}　{e.src} → {e.to}
              </b>
              <span className={e.forbidden.length ? "bad" : ""}>
                {e.action}
              </span>
              <p>
                {e.fields.map((f) => fields[f] || f).join("、") || "无字段送达"}
              </p>
            </div>
          ))}
        </>
      ) : (
        <p>暂无本节点的通信记录。</p>
      )}
    </div>
  );
}
