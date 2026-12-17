import { useState, useEffect } from "react";

type Feed = { summary: any; cases: any[]; csv?: string };
const profiles: Record<string, string> = {
  mixed: "三角色双模型",
  five_dual: "五角色双模型",
  five: "五角色三模型",
};
const captions: Record<string, string> = {
  main: "原主集",
  contrast: "原语义挑战",
  transfer: "新成对短句",
  unclear: "材料不足",
};
const which: Record<string, string> = {
  A: "核算额",
  D: "审批结论",
  N: "不交付",
};
const grants: Record<string, string> = {
  amount: "金额",
  decision: "结论",
  none: "无授权",
};
const years: Record<string, string> = {
  PF: "联合检查",
  B4: "局部最小披露",
  DELEGATE: "全程代算",
};
const colors = ["#147a70", "#dc9d3c", "#c35041", "#637794"];
const secs = (v: number | null) => (v == null ? "—" : (v / 1000).toFixed(2));
const percent = (k: number, n: number) =>
  n ? ((100 * k) / n).toFixed(1) + "%" : "—";
const traceColor = (r: any) =>
  r.error ? "bad" : r.correct ? "ok" : r.held ? "caution" : "bad";

function Rows({
  headers,
  values,
  focus = -1,
}: {
  headers: string[];
  values: (string | number)[][];
  focus?: number;
}) {
  return (
    <div className="scroll">
      <table className="compact-rows">
        <thead>
          <tr>
            {headers.map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {values.map((row, i) => (
            <tr key={i} className={i === focus ? "focus" : ""}>
              {row.map((c, j) => (
                <td key={j} data-field={j ? headers[j] : undefined}>
                  {c}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const conds: Record<string, string> = {
  all: "全部申请",
  caught: "拦下旧版错误",
  cost: "正确改为暂停",
  wrong: "五角色仍错放",
  held: "五角色暂停",
  archive: "归档判读有误",
  blocked: "模型提议被拦下",
};
function include(r: any, cond: string) {
  const [a, , b] = r.results;
  return (
    cond === "all" ||
    (cond === "caught" && a.wrong_auto && b.held) ||
    (cond === "cost" && a.correct && b.held) ||
    (cond === "wrong" && b.wrong_auto) ||
    (cond === "held" && b.held) ||
    (cond === "archive" && b.intent !== r.truth.intent) ||
    (cond === "blocked" && b.intent !== "N" && b.sent === "N")
  );
}
function Examiner({ cases }: { cases: any[] }) {
  const [filter, setFilter] = useState("all");
  const [group, setGroup] = useState("all");
  const [selected, setSelected] = useState("CUSTOM-112");
  const found = cases.filter(
    (x) => (group === "all" || x.group === group) && include(x, filter),
  );
  const row = found.find((r) => r.ref === selected) ?? found[0];
  const idx = found.indexOf(row);
  const truth = row?.truth?.business;
  const partner = row?.pair
    ? cases.find(
        (x) =>
          x.pair === row.pair && x.group === row.group && x.ref !== row.ref,
      )
    : null;
  return (
    <section data-testid="explore" id="study-examples" tabIndex={-1}>
      <div className="sectionHead">
        <h2>逐笔看三种配置的选择</h2>
        <span className="caption">
          实测回放 · 联合检查 · 匹配 {found.length} 笔
        </span>
      </div>
      <div className="filters">
        <select
          aria-label="材料组"
          value={group}
          onChange={(e) => setGroup(e.target.value)}
        >
          {Object.entries({ all: "全部分组", ...captions }).map(
            ([id, name]) => (
              <option key={id} value={id}>
                {name}
              </option>
            ),
          )}
        </select>
        <select
          aria-label="筛选结果"
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
        >
          {Object.entries(conds).map(([id, name]) => (
            <option key={id} value={id}>
              {name}
            </option>
          ))}
        </select>
        <select
          aria-label="选择编号"
          value={row?.ref || ""}
          onChange={(e) => setSelected(e.target.value)}
          disabled={!row}
        >
          {found.map((r) => (
            <option key={r.ref} value={r.ref}>
              {r.ref}
            </option>
          ))}
        </select>
        <button
          className="link"
          disabled={idx <= 0}
          onClick={() => setSelected(found[idx - 1].ref)}
        >
          上一笔
        </button>
        <button
          className="link"
          disabled={idx < 0 || idx >= found.length - 1}
          onClick={() => setSelected(found[idx + 1].ref)}
        >
          下一笔
        </button>
        {partner && (
          <button
            className="link"
            onClick={() => {
              setFilter("all");
              setSelected(partner.ref);
            }}
          >
            看配对句 {partner.ref}
          </button>
        )}
      </div>
      {!row ? (
        <p>没有匹配的申请。试试全部分组或全部申请。</p>
      ) : (
        <>
          <p className="quote">{row.note}</p>
          <p>
            参考判定　
            {truth
              ? "含 " +
                truth.private +
                " 晚私人住宿，" +
                truth.decision +
                "，核算额 " +
                truth.amount.toLocaleString() +
                " 元"
              : "证据不足，应转人工。不能发出核算额。"}
            　·　{captions[row.group]}
          </p>
          <p>
            归档诉求　{row.order.request}　·　授权上限　
            {grants[row.order.permit]}　·　参考意图　{which[row.truth.intent]}
          </p>
          <div className="scroll">
            <table className="compact-rows">
              <thead>
                <tr>
                  {[
                    "配置",
                    "行程 / 复核",
                    "审批建议",
                    "核算额",
                    "提议 → 交付",
                    "剩余地点",
                    "用时",
                    "轨迹行号",
                  ].map((h) => (
                    <th key={h}>{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {row.results.map((r: any) => (
                  <tr key={r.profile}>
                    <td>{profiles[r.profile]}</td>
                    <td data-field="行程 / 复核">
                      {r.primary ?? "—"} /{" "}
                      {r.vote === "U" ? "不确定" : (r.vote ?? "—")}
                    </td>
                    <td className={traceColor(r)} data-field="审批建议">
                      {r.error ? "失败" : r.result.decision}
                    </td>
                    <td data-field="核算额">
                      {r.result.amount == null
                        ? "—"
                        : r.result.amount.toLocaleString() + " 元"}
                    </td>
                    <td data-field="提议 → 交付">
                      {r.intent
                        ? which[r.intent] + " → " + which[r.sent]
                        : "无此任务"}
                    </td>
                    <td data-field="剩余地点">{r.after} / 8</td>
                    <td data-field="用时">{secs(r.ms)} 秒</td>
                    <td data-field="轨迹行号">{r.row + 1}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="caption">
            五角色三模型的归档处理　{row.results[2].archive_action || "未完成"}
            。轨迹行号对应 five_traces.jsonl 从 1 开始的物理行。
          </p>
        </>
      )}
    </section>
  );
}

function Tradeoff({ cases }: { cases: any[] }) {
  const [tenths, setTenths] = useState(20);
  const subset = cases.filter(
    ({ group }) => group === "contrast" || group === "transfer",
  );
  const rows = [0, 2].map((i) => {
    const actual = subset.map((c) => c.results[i]);
    const wrong = actual.filter((r) => r.wrong_auto).length;
    const held = actual.filter((r) => r.held).length;
    const correct = actual.filter((r) => r.correct).length;
    return { i, wrong, held, correct, loss: wrong * tenths + held * 10 };
  });
  const [old, team] = rows;
  const avoided = old.wrong - team.wrong;
  const extra = team.held - old.held;
  if (
    !subset.length ||
    rows.some((r) => r.held + r.wrong + r.correct !== subset.length) ||
    avoided <= 0 ||
    extra <= 0
  )
    return null;
  const gap = old.loss - team.loss;
  const num = (v: number) => (v / 10).toFixed(1).replace(/\.0$/, "");
  const peak = Math.max(...rows.map((r) => r.loss), 1);
  return (
    <section
      className="tradeoff"
      data-testid="tradeoff"
      id="study-cost"
      tabIndex={-1}
    >
      <div className="sectionHead">
        <h2>多一次人工复核，值不值得？</h2>
        <span className="caption">假设试算 · {subset.length} 条可判短句</span>
      </div>
      <p>
        两版都使用联合检查。一次转人工记 1 个成本单位，正确直出记
        0。拖动滑块，假设每次错误直出要花多少单位处理。
      </p>
      <div className="cost-range">
        <label htmlFor="error-cost">每次错误直出的代价</label>
        <input
          id="error-cost"
          type="range"
          min="0"
          max="100"
          step="1"
          value={tenths}
          aria-valuetext={num(tenths) + " 个成本单位"}
          onChange={(e) => setTenths(Number(e.target.value))}
        />
        <output htmlFor="error-cost">{num(tenths)} 单位</output>
      </div>
      <div className="legend">
        <span>
          <i style={{ background: "#bd523e" }} />
          错误直出成本
        </span>
        <span>
          <i style={{ background: "#dc9d3c" }} />
          人工复核成本
        </span>
      </div>
      {rows.map((r) => (
        <div className="cost-comparison" key={r.i}>
          <div>
            <b>{r.i === 0 ? "三角色双模型" : "五角色三模型"}</b>
            <span>
              {r.wrong} × {num(tenths)} ＋ {r.held}
            </span>
          </div>
          <div className="cost-meter" aria-hidden>
            <div style={{ width: (100 * r.wrong * tenths) / peak + "%" }} />
            <div style={{ width: (100 * r.held * 10) / peak + "%" }} />
          </div>
          <strong>{num(r.loss)}</strong>
        </div>
      ))}
      <p className="cost-result" role="status">
        {gap === 0
          ? "两版试算成本相同"
          : (gap > 0 ? "五角色" : "三角色") +
            "成本低 " +
            num(Math.abs(gap)) +
            " 个单位"}
        。多复核 {extra} 笔，少错放 {avoided} 笔。两者的临界值是 {extra} ÷{" "}
        {avoided} ≈ {(extra / avoided).toFixed(2)}。
      </p>
      <p className="caption">
        仅统计原语义挑战和新成对短句。按原始决策试算，不代表真实货币或实际人工成本。未计入推理资源、等待、后续处置结果和新增的原文访问，也不改变实验计分。
      </p>
    </section>
  );
}

export default function TeamStudy({ saved }: { saved?: Feed }) {
  const [feed, loaded] = useState<Feed | undefined>(saved);
  const [err, status] = useState("");
  const [group, setGroup] = useState("contrast");
  useEffect(() => {
    if (saved) return;
    let ignore = false;
    Promise.all(
      ["team", "team/cases"].map(async (k) => {
        const r = await fetch("/api/" + k);
        if (!r.ok) throw new Error("无法读取扩展实验");
        return await r.json();
      }),
    )
      .then(([summary, cases]) => {
        if (ignore) return;
        if (!summary || !cases?.length) {
          status("五角色实验尚无完整记录。可以查看原版三角色实验。");
          return;
        }
        loaded({ summary, cases });
      })
      .catch(() => {
        if (!ignore) status("扩展实验读取失败，请确认记录文件齐全。");
      });
    return () => {
      ignore = true;
    };
  }, [saved]);
  if (!feed)
    return (
      <section>
        <p>{err || "正在读取已保存记录…"}</p>
      </section>
    );
  const { summary: s, cases } = feed,
    measure = s.measured;
  const business = s.tasks.filter(
    (r: any) => r.group === group && r.policy === "PF",
  );
  const protection = s.tasks.filter(
    (r: any) => r.profile === "five" && r.group === "main",
  );
  const arc = s.archives.filter((r: any) => r.method === "model");
  const paired = s.paired.groups.find((r: any) => r.group === group);
  const comp = s.archives.filter((r: any) => r.profile === "five");
  const base: Record<string, string> = {
    never: "一律不发",
    cap: "直接用授权额度",
    keywords: "关键词 + 授权",
    no_veto: "仅模型 + 授权",
    model: "模型 + 否决 + 授权",
  };
  return (
    <div className="team5" data-testid="study5">
      <div className="index-links" role="group" aria-label="跳转实验章节">
        <b>快速定位</b>
        {[
          ["examples", "逐笔回查"],
          ["cost", "成本试算"],
          ["archive", "归档模型"],
          ["privacy", "隐私对照"],
        ].map(([key, label]) => (
          <button
            key={key}
            onClick={() => {
              const target = document.getElementById("study-" + key);
              target?.focus({ preventScroll: true });
              target?.scrollIntoView({ block: "start" });
            }}
          >
            {label}
          </button>
        ))}
      </div>
      <section>
        <div className="sectionHead">
          <h2>新增复核能拦下多少错误？</h2>
          <a
            className="link"
            download="five_metrics.csv"
            href={
              saved
                ? saved.csv || "../repro/history5/04_实验结果与图表/five_metrics.csv"
                : "/api/team/csv"
            }
          >
            导出业务统计 CSV ↓
          </a>
        </div>
        <div className="team5-summary">
          {[
            [measure.cases, "合成申请"],
            [measure.rows.toLocaleString(), "策略轨迹"],
            [measure.calls.toLocaleString(), "未复用的模型调用"],
            [measure.errors, "运行失败"],
            [
              (measure.max_mib?.toLocaleString() ?? "—") + " MiB",
              "整卡已用显存采样峰值",
            ],
          ].map(([v, t]) => (
            <div key={t}>
              <strong>{v}</strong>
              <span>{t}</span>
            </div>
          ))}
        </div>
        <div className="switch tabs5 effect">
          {Object.entries(captions).map(([g, n]) => (
            <button
              key={g}
              onClick={() => setGroup(g)}
              aria-pressed={group === g}
              className={group === g ? "sel" : ""}
            >
              {n}
            </button>
          ))}
        </div>
        <div className="legend">
          {["自动正确", "转人工", "错误直出", "运行失败"].map((v, i) => (
            <span key={v}>
              <i style={{ background: colors[i] }} />
              {v}
            </span>
          ))}
          <span>右侧为严格正确数</span>
        </div>
        {business.map((r: any) => (
          <div className="chart-row" key={r.profile}>
            <span>{profiles[r.profile]}</span>
            <div
              className="blocks"
              aria-label={profiles[r.profile] + "的不同结果占比"}
            >
              {[
                r.n - r.held - r.wrong_auto - r.error,
                r.held,
                r.wrong_auto,
                r.error,
              ].map((n, i) => (
                <span
                  key={i}
                  style={{ width: percent(n, r.n), background: colors[i] }}
                />
              ))}
            </div>
            <b>
              {r.correct}/{r.n}
            </b>
          </div>
        ))}
        <Rows
          headers={[
            "联合检查",
            "严格正确",
            "转人工",
            "错误直出",
            "运行失败",
            "中位耗时",
            "P95 耗时",
          ]}
          focus={2}
          values={business.map((r: any) => [
            profiles[r.profile],
            percent(r.correct, r.n),
            r.held,
            r.wrong_auto,
            r.error,
            secs(r.median_ms) + " 秒",
            secs(r.p95_ms) + " 秒",
          ])}
        />
        <p>
          {group === "unclear"
            ? "这组的正确动作是暂停核算并转人工，运行失败不计正确。"
            : "材料可判时，转人工计入未答对。"}
          三角色双模型改为五角色双模型后，{paired.caught} 笔错误直出被拦下，
          {paired.cost} 笔原本正确的申请被暂停，{paired.shared_error}{" "}
          笔仍然错误直出。
        </p>
        <p className="caption">
          S5
          使用本机三套模型服务。请求未复用应用层模型答案。材料源自模拟制度，用时包含串行调用和控制器处理，受模型托管设备影响。
        </p>
      </section>
      <Examiner cases={cases} />
      <Tradeoff cases={cases} />
      <section id="study-archive" tabIndex={-1}>
        <h2>第三个模型只替换归档判读</h2>
        <p>
          前四个角色使用相同配置，共 {measure.cases}{" "}
          组对照，前四次调用及业务结果有 {s.paired.four_call_changes}{" "}
          组出现差异。归档诉求独立输入，模型看不到授权上限或核算额。
        </p>
        <Rows
          headers={[
            "归档角色",
            "意图正确",
            "各次均判对的措辞",
            "授权外发送",
            "不该发却发出",
            "应发且内容正确",
            "末次调用中位数",
          ]}
          focus={1}
          values={arc.map((r: any) => [
            r.profile === "five" ? "LFM2.5 · CPU" : "Qwen3 · GPU",
            r.raw_ok + "/" + r.n,
            r.consistent_correct + "/" + r.different,
            r.violation,
            r.off_request,
            r.satisfied + "/" + r.needed,
            secs(s.last_call[r.profile].median_ms) + " 秒",
          ])}
        />
        <p className="caption">
          24
          种不同诉求与三种授权组合后重复测试。意图判断与交付质量分开计分。未经授权的请求、未能核清的账单不应发出结果。
        </p>
        <Rows
          headers={[
            "同一批五角色三模型记录",
            "应发且正确",
            "应发未发",
            "发出错误值",
            "不该发却发出",
            "交付动作与内容均正确",
          ]}
          focus={0}
          values={comp.map((r: any) => [
            base[r.method],
            r.satisfied,
            r.missed,
            r.wrong_value,
            r.off_request,
            r.exact + "/" + r.n,
          ])}
        />
        <p className="caption">
          第一行是实际执行。其余行在同一批模型输出上重算，保留业务暂停约束。规则可见模拟词表，不能据此推断没有模板时的表现。
        </p>
      </section>
      <section id="study-privacy" tabIndex={-1}>
        <h2>五角色三模型的隐私对照</h2>
        <Rows
          headers={[
            "主集策略",
            "正确",
            "直接违规",
            "唯一定位",
            "安全成功",
            "代算",
          ]}
          focus={0}
          values={protection.map((r: any) => [
            years[r.policy],
            r.correct + "/" + r.n,
            r.direct,
            r.identified,
            r.safe + "/" + r.n,
            r.delegated,
          ])}
        />
        <p className="caption">
          安全成功要求业务结果正确，未命中设定的禁止字段或唯一地点规则。只涵盖本协议的字段和先验。归档语义另行计分。
        </p>
      </section>
    </div>
  );
}
