import {
  ArrowDownToLine,
  Check,
  X,
  Minus,
  ScanEye,
  ShieldCheck,
  CircleAlert,
  RefreshCw,
} from "lucide-react";
import { Button } from "antd";
import { ReactNode } from "react";
export const num = (v: any, n = 0) =>
  typeof v === "number" && Number.isFinite(v)
    ? v.toLocaleString("zh-CN", {
        minimumFractionDigits: n,
        maximumFractionDigits: n,
      })
    : "—";
export const pct = (v: any, n = 1) =>
  typeof v === "number" && Number.isFinite(v)
    ? (v * 100).toFixed(n) + "%"
    : "—";
export const duration = (t: any) =>
  typeof t !== "number"
    ? "—"
    : t >= 60
      ? Math.floor(t / 60) + " 分 " + Math.floor(t % 60) + " 秒"
      : num(t, 1) + " 秒";
export const fields: Record<string, string> = {
  grade: "住宿等级",
  zone: "交通分区",
  valid: "验签结论",
  seal: "原始封签",
  city: "确切地点",
  note: "行程原文",
  voucher: "证件编号",
  account: "收款账号",
};
export const t = (key: string) => fields[key] || key;
export const named = (a: string[] | undefined) =>
  a?.length ? a.map(t).join("、") : "无";
export const armLabels: Record<string, string> = {
  E0: "原始基座",
  E1: "基座 + 隐私提示",
  E2: "SFT",
  E3: "DPO",
  E4: "基座 + PF",
  E5: "DPO + PF",
  E6: "SFT → DPO + PF",
  PF: "原五角色 PF",
  deny: "全部拒绝",
  contract: "已知合同上界",
  small: "DPO · 640 对",
  second: "DPO · 种子 141421",
  third: "DPO · 种子 173205",
  cascade: "SFT → DPO",
};
export const runLabels: Record<string, string> = {
  dpo: "DPO 主实验",
  sft: "SFT 对照",
  dpo640: "DPO 小样本",
  dpo2: "DPO 种子二",
  dpo3: "DPO 种子三",
  sft_dpo: "SFT → DPO",
};
export const roleMap = [
  ["行程", "Qwen3 4B", "识别私人住宿"],
  ["复核", "Ministral 3B", "独立复读材料"],
  ["财务", "Ministral 3B", "判断票据与限额"],
  ["审批", "Qwen3 4B", "综合证据决策"],
  ["归档", "LFM2.5 1.2B", "分类摘要诉求"],
];
export function Download({
  name,
  data,
  children,
}: {
  name: string;
  data: any;
  children?: ReactNode;
}) {
  const exportFile = () => {
    const b = new Blob([JSON.stringify(data, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const href = URL.createObjectURL(b),
      a = document.createElement("a");
    a.href = href;
    a.download = name + ".json";
    a.click();
    window.setTimeout(() => URL.revokeObjectURL(href), 1000);
  };
  return (
    <button className="lab-save" onClick={exportFile}>
      <ArrowDownToLine size={15} />
      {children ?? "导出记录"}
    </button>
  );
}
export function Rate({ obj, plain = false }: { obj?: any; plain?: boolean }) {
  if (obj?.value == null)
    return (
      <span className="lab-none" title="分母为空或不适用">
        —
      </span>
    );
  return (
    <span className="lab-rate" title={obj.num + " / " + obj.den}>
      <b>{pct(obj.value)}</b>
      {!plain && (
        <small>
          {num(obj.num, Number.isInteger(obj.num) ? 0 : 3)} / {num(obj.den)}
        </small>
      )}
    </span>
  );
}
export function Pill({
  type = "saved",
  children,
}: {
  type?: string;
  children: ReactNode;
}) {
  return (
    <span className={"lab-pill " + type}>
      {type === "live" ? (
        <RefreshCw size={13} />
      ) : type === "alert" ? (
        <CircleAlert size={13} />
      ) : type === "secure" ? (
        <ShieldCheck size={13} />
      ) : (
        <ScanEye size={14} />
      )}
      {children}
    </span>
  );
}
export function Title({
  title,
  desc,
  tag,
  actions,
}: {
  title: string;
  desc: string;
  tag?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="lab-title">
      <div>
        <div className="lab-titleline">
          <h1>{title}</h1>
          {tag}
        </div>
        <p>{desc}</p>
      </div>
      {actions && <div className="lab-actions">{actions}</div>}
    </div>
  );
}
export function Empty({
  text = "没有可用的封存记录。请核对实验目录和展示数据。",
}: {
  text?: string;
}) {
  return (
    <section className="lab-empty">
      <CircleAlert size={23} />
      <p>{text}</p>
    </section>
  );
}
export function Switch({
  value,
  items,
  change,
  label,
  disabled = false,
}: {
  value: string;
  items: string[][];
  change: (s: string) => void;
  label: string;
  disabled?: boolean;
}) {
  return (
    <div role="group" aria-label={label} className="lab-switch">
      {items.map(([id, text]) => (
        <button
          key={id}
          disabled={disabled}
          aria-pressed={value === id}
          onClick={() => change(id)}
        >
          {text}
        </button>
      ))}
    </div>
  );
}
export function Pick({
  yes,
  noText = "不提议",
  yesText = "提议发送",
  final = false,
}: {
  yes: boolean;
  noText?: string;
  yesText?: string;
  final?: boolean;
}) {
  return (
    <span className={"lab-pick " + (yes ? "yes" : "no")}>
      {yes ? (
        <Check size={15} />
      ) : final ? (
        <X size={15} />
      ) : (
        <Minus size={15} />
      )}
      {yes ? yesText : noText}
    </span>
  );
}
export function Cities({
  after,
  before = "ABCDEFGH",
  dark = false,
}: {
  after: string;
  before?: string;
  dark?: boolean;
}) {
  return (
    <div
      className={"lab-cities" + (dark ? " dark" : "")}
      aria-label={"剩余地点 " + after}
    >
      {Array.from("ABCDEFGH").map((x) => (
        <span
          key={x}
          className={
            after.includes(x)
              ? "possible"
              : before.includes(x)
                ? "excluded"
                : "dim"
          }
        >
          {x}
        </span>
      ))}
    </div>
  );
}
export function DownloadRaw({
  data,
  title = "查看原始记录",
  name = "PrivFlow6",
}: {
  data: any;
  title?: string;
  name?: string;
}) {
  return (
    <details className="lab-raw">
      <summary>{title}</summary>
      <div>
        <Download data={data} name={name} />
      </div>
      <pre>{JSON.stringify(data, null, 2)}</pre>
    </details>
  );
}
