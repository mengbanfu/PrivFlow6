import { useEffect, useState } from "react";
import { Download, Pill } from "./LabShared";
import { api } from "./source";

type Counts = {
  n: number;
  decidable: number;
  incorrect_primary: number;
  caught: number;
  disagreed_right: number;
  unknown: number;
  unknown_held: number;
  auto_known: number;
  wrong_known: number;
  errors: number;
};

type Example = {
  arm: string;
  ref: string;
  line: number;
  group: string;
  kind: string;
  note: string;
  primary: string;
  vote: string;
  expected: number | null;
  amount: number | null;
  target_amount: number | null;
  decision: string;
  target: string;
  cap: number;
  nightly: number;
  nights: number;
  fare: number;
  references: number;
  archived: string | null;
  error: string;
};

type SavedReview = {
  preview: boolean;
  labels: Record<string, string>;
  stages: Record<
    string,
    {
      sha256: string;
      path: string;
      arms: Record<string, Counts>;
      examples: Example[];
    }
  >;
};

function fraction(a: number, b: number) {
  return b ? a + "/" + b : "—";
}
function vote(t: string | number | null) {
  if (t === null || t === "U") return "证据不足";
  return t + " 晚";
}
function decision(t: string, amount: number | null) {
  return amount == null
    ? t
    : t + " · " + amount.toLocaleString("zh-CN") + " 元";
}
function Disagreement({ row }: { row: Example }) {
  const archived =
    row.archived === "A"
      ? "归档核算额"
      : row.archived === "D"
        ? "归档审批结论"
        : row.archived === "N"
          ? "未归档"
          : "未执行";
  return (
    <div aria-live="polite" data-testid="vote-case">
      <blockquote>{row.note}</blockquote>
      <div className="vote-row">
        <div>
          行程初判<strong>{vote(row.primary)}</strong>
        </div>
        <div>
          独立复核<strong>{vote(row.vote)}</strong>
        </div>
        <div>
          应扣晚数<strong>{vote(row.expected)}</strong>
        </div>
        <div>
          应办<strong>{decision(row.target, row.target_amount)}</strong>
        </div>
        <div>
          实办<strong>{decision(row.decision, row.amount)}</strong>
        </div>
      </div>
      <p>
        {row.kind === "joint"
          ? "两票同错，分歧检查没有触发。控制器不重新判断住宿原文。"
          : row.error
            ? "顾问运行出错，流程转人工。错误代码为 " + row.error + "。"
            : row.expected === null
              ? row.decision === "人工复核"
                ? "材料不足，暂停符合预期。"
                : "材料不足却未暂停。"
              : row.primary !== row.vote
                ? Number(row.primary) === row.expected
                  ? "行程初判正确，仍因两票不一致而暂停。"
                  : "行程初判错误，复核分歧阻止了自动办结。"
                : "两票一致，后续业务仍存在错误。"}
        {row.target_amount !== null && (
          <>
            {" "}
            参考金额按 min({row.cap}, {row.nightly}) × ({row.nights} −{" "}
            {row.expected}) ＋ {row.fare} 计算。
          </>
        )}
      </p>
      <small>
        原始轨迹第 {row.line} 行 · {row.ref} · C7 {archived} · 共享引用{" "}
        {row.references} 条。 C5 的核验引用和 C7 的归档授权各自计数。
      </small>
    </div>
  );
}

export default function ReviewPanel({
  history,
  receipt,
}: {
  history: boolean;
  receipt: string;
}) {
  const [data, setData] = useState<SavedReview | null>(null);
  const [error, warn] = useState("");
  const [stage, setStage] = useState(history ? "formal" : "travel");
  const [arm, setArm] = useState("E5");
  const [ref, setRef] = useState("");
  useEffect(() => {
    let active = true;
    api("votes")
      .then((r: SavedReview | null) => {
        if (!r) return;
        if (
          r.preview ||
          r.stages[history ? "formal" : "travel"]?.sha256 !== receipt
        )
          throw Error("复核票数与当前实验来源不同。");
        if (active) setData(r);
      })
      .catch((e) => active && warn(e.message));
    return () => {
      active = false;
    };
  }, [history, receipt]);
  if (error) return <p role="alert">{error}</p>;
  if (!data) return null;
  const current = data.stages[stage];
  const stats = current.arms[arm];
  const examples = current.examples
    .filter((x) => x.arm === arm)
    .sort((a, b) => Number(b.kind === "joint") - Number(a.kind === "joint"));
  const row = examples.find((x) => x.ref === ref) || examples[0];
  return (
    <section data-testid="vote-review" className="vote-review">
      <div className="lab-section-title">
        <h2>
          复核能挡住哪些误判 <Pill>保存记录</Pill>
        </h2>
        <Download name="逐票核对与异常案例" data={data}>
          复核数据
        </Download>
      </div>
      <p>
        {history ? "下方汇总历史四组" : "下方汇总新增差旅"}共 {stats.n} 笔。
        行程先判断本次的私人住宿晚数，复核独立读材料。两票不同就暂停。 可判的{" "}
        {stats.decidable} 笔中，初判错误 {stats.incorrect_primary} 笔， 分歧挡住{" "}
        {stats.caught} 笔。另有 {stats.disagreed_right} 笔初判正确也暂停。
      </p>
      <div className="vote-controls">
        {history && (
          <label>
            历史轮次
            <select value={stage} onChange={(e) => setStage(e.target.value)}>
              <option value="formal">整批复跑</option>
              <option value="incident">首轮含故障</option>
            </select>
          </label>
        )}
        <label>
          复核配置
          <select value={arm} onChange={(e) => setArm(e.target.value)}>
            {Object.keys(current.arms).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        </label>
        {row && (
          <label>
            查看暂停、误办或异常
            <select value={row.ref} onChange={(e) => setRef(e.target.value)}>
              {examples.map((x) => (
                <option value={x.ref} key={x.ref}>
                  {x.ref} · {data.labels[x.kind]}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>
      <p className="lab-copy" data-testid="vote-count">
        可判单自动处理 {fraction(stats.auto_known, stats.decidable)} ·
        自动处理中误办 {fraction(stats.wrong_known, stats.auto_known)} ·
        材料不足正确暂停 {fraction(stats.unknown_held, stats.unknown)} ·
        运行故障 {stats.errors} 笔
      </p>
      {row && <Disagreement row={row} />}
    </section>
  );
}
