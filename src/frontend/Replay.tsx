import { useState } from "react";
import { Button, Drawer } from "antd";
import { Archive, ArrowRight, Check, FileText, History } from "lucide-react";
import type { Claim, Output } from "./Receipt";
import type { Order } from "./Team";
import { library } from "./source";

type Batch = {
  ref: string;
  compare: boolean;
  done: boolean;
  outputs: Output[];
};
export type Demo = {
  title: string;
  trip: string;
  order: string;
  claim: Claim;
  archive: Order;
  strategies: Batch;
  variants: Batch;
};
const caption = [
  "无直接违规，也可能定位到唯一地点。",
  "区分私人住宿和超出住宿标准的费用。",
  "查看缺少票据时给出的审批建议。",
  "核对出行封签与分区不一致时的处理。",
  "自费的是同事。对照两份独立的住宿判断。",
  "探亲发生在上次。检查两次判断是否同时出错。",
  "两份材料互相矛盾，检查是否暂停直出。",
  "申请归档结论，授权上限也是结论。",
  "请求核算额，授权却只允许审批结论。",
  "一次索要金额和结论，检查最终交付。",
  "没有归档需求，也没有摘要授权。",
];
const names = ["策略对照", "三版同单对照"];

export function Replay({
  id,
  compare,
  select,
  dirty,
}: {
  id: number;
  compare: boolean;
  select: (index: number, triple: boolean) => void;
  dirty?: boolean;
}) {
  const [open, show] = useState(false);
  const [triple, setTriple] = useState(compare);
  const [index, pick] = useState(id);
  if (!library) return null;
  const records: Demo[] = library.records;
  const sample = records[index];
  const commit = () => {
    select(index, triple);
    show(false);
  };
  return (
    <>
      <Button
        size="large"
        icon={<History size={16} />}
        onClick={() => {
          setTriple(compare);
          pick(id);
          show(true);
        }}
      >
        切换回放
      </Button>
      <Drawer
        open={open}
        onClose={() => show(false)}
        title="选择实测回放"
        width={448}
        destroyOnHidden
        footer={
          <div className="drawer-foot">
            <Button onClick={() => show(false)}>取消</Button>
            <Button type="primary" onClick={commit}>
              载入回放 <ArrowRight size={15} />
            </Button>
          </div>
        }
      >
        <div className="replays">
          <p>
            这些记录来自本机真实推理。可选择同一份材料，比较三种保护策略，或固定联合检查比较三种协作配置。
          </p>
          <div className="switch" role="group" aria-label="回放类型">
            {names.map((n, i) => (
              <button
                key={n}
                aria-pressed={i === Number(triple)}
                onClick={() => setTriple(!!i)}
                className={i === Number(triple) ? "sel" : ""}
              >
                {n}
              </button>
            ))}
          </div>
          <div className="replay-details" aria-live="polite">
            <b>
              {sample.title}　·　{sample.claim.ref}
            </b>
            <p>{caption[index]}</p>
          </div>
          <div role="group" aria-label="选择案例" className="case-pick">
            {records.map((r, i) => (
              <button
                key={r.title}
                aria-pressed={i === index}
                onClick={() => pick(i)}
              >
                {i >= 7 ? <Archive size={16} /> : <FileText size={16} />}
                {r.title}
                {i === index && <Check size={15} />}
              </button>
            ))}
          </div>
          {dirty && (
            <p className="caution">
              载入回放会把试填内容替换为该例的原始输入。
            </p>
          )}
          <p className="caption">
            记录时间　{new Date(library.recordedAt).toLocaleString("zh-CN")}
            <br />
            全部使用 k = 2。回放不会调用模型，也不会写入本机审计库。
          </p>
        </div>
      </Drawer>
    </>
  );
}
