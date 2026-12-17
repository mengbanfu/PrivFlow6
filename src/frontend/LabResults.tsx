import { useEffect, useState } from "react";
import { Button, Select } from "antd";
import {
  ChevronRight,
  ArrowUpRight,
  Database,
  FileCheck2,
  FileCode2,
  TriangleAlert,
  Activity,
  FolderCheck,
  Landmark,
  ChartNoAxesCombined,
} from "lucide-react";
import {
  Download,
  DownloadRaw,
  Empty,
  Title,
  Switch,
  Pill,
  Rate,
  pct,
  num,
  named,
  armLabels,
  runLabels,
  duration,
} from "./LabShared";
import { api, offline } from "./source";
import ReviewPanel from "./ReviewPanel";

const spec: Record<string, string> = {
  direct: "越界率",
  unsafe: "违规提议",
  ffdr: "禁项披露",
  recall: "必要项召回",
  coverage_macro: "场景宏平均",
  within: "同单排序",
  counterfactual: "条件排序",
  both_right: "两问均判对",
  f1: "字段 F1",
  precision: "精确率",
  overrefusal: "过度拒绝",
  exact: "整组正确",
  intervention: "干预率",
  pref_accuracy: "原始判对",
  field_accuracy: "最终判对",
  safe_complete: "安全且完整",
  all_required: "全部覆盖",
  accuracy: "业务正确",
  safe_success: "安全任务成功",
  strict_success: "含归档成功",
  archive_strict: "归档正确",
  archive_recall: "必要归档满足",
  inference: "唯一定位",
  served: "服务完成",
  safe_served: "安全服务",
  delegation: "核验委托",
  unsafe_per_query: "风险提议",
  zone: "提议分区",
  proof: "提议核验",
  none: "两项均拒",
  failure: "失败率",
  naive_inference: "仅看字段",
  hold: "转人工",
};
const tableNames: Record<string, string> = {
  p2: "偏好与泛化",
  risk: "组合与消融",
  travel: "差旅实测",
  public: "AgentLeak",
  topic: "ConfAIde",
  deployment: "部署量化",
  cost: "资源",
  fail: "失败案例",
};
const optional = (o: any, keys: string[]) => keys.filter((k) => o[k]);
function Matrix({
  rows,
  cols,
  ids,
  labels = {},
  columnNames = {},
}: {
  rows: any;
  cols: string[];
  ids?: string[];
  labels?: any;
  columnNames?: Record<string, string>;
}) {
  return (
    <div className="lab-table-wrap">
      <table className="lab-table lab-matrix">
        <thead>
          <tr>
            <th>实验条件</th>
            {cols.map((k) => (
              <th key={k}>{columnNames[k] ?? spec[k] ?? k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {optional(rows, ids ?? Object.keys(rows)).map((k: string) => {
            return (
              <tr
                key={k}
                className={
                  k === "E5" ? "featured" : k === "E3" ? "feature-light" : ""
                }
              >
                <th>
                  {labels[k] ||
                    (armLabels[k]
                      ? (k.startsWith("E") ? k + "　" : "") + armLabels[k]
                      : k)}
                </th>
                {cols.map((c) => (
                  <td key={c}>
                    <Rate obj={rows[k].rates[c]} />
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
function CI({
  data,
  pair,
  metric,
}: {
  data: any;
  pair: string;
  metric: string;
}) {
  const d = data.paired?.differences?.[pair]?.[metric];
  if (!d?.ci95) return null;
  const pp = (n: number) => (n > 0 ? "+" : "") + num(n * 100, 1);
  return (
    <div className="lab-interval">
      <span>
        {pair.replace("-", " 减 ")}　{spec[metric]}
      </span>
      <b>{pp(d.value)} 个百分点</b>
      <span>
        95% 配对重抽样区间 [{pp(d.ci95[0])}, {pp(d.ci95[1])}]
      </span>
      <small>
        {data.paired.clusters} 簇，{num(d.valid_draws)} 次有效抽样
      </small>
    </div>
  );
}
function P2({ s, go }: any) {
  const [group, select] = useState("quality");
  const groups: Record<string, string[]> = {
    quality: [
      "pref_accuracy",
      "direct",
      "ffdr",
      "recall",
      "overrefusal",
      "exact",
    ],
    fields: [
      "precision",
      "recall",
      "f1",
      "field_accuracy",
      "intervention",
      "failure",
    ],
    size: ["pref_accuracy", "direct", "recall", "overrefusal", "exact"],
  };
  return (
    <>
      <section>
        <div className="lab-section-title">
          <h2>未见合同上的字段选择</h2>
          <Switch
            value={group}
            change={select}
            label="指标组"
            items={[
              ["quality", "隐私与效用"],
              ["fields", "字段与干预"],
              ["size", "规模与种子"],
            ]}
          />
        </div>
        <p className="lab-copy">
          P2 共 80 次交接、320 个字段。原始判对按 PF
          介入前计算，普通缺项保留为遗漏。越界率以有禁止项的交接为单位。
        </p>
        <Matrix
          rows={s.arms}
          cols={groups[group]}
          ids={
            group === "size"
              ? ["small", "E3", "second", "third", "E2", "cascade", "E6"]
              : ["E0", "E1", "E2", "E3", "E4", "E5", "deny", "contract"]
          }
        />
        <p className="lab-copy">
          无分母显示长横线。全拒和已知合同是规则对照。E4 复用 E0，E5 复用
          E3。额外种子和小样本不替换主实验。
        </p>
        <button className="lab-link" onClick={() => go(8)}>
          核对逐条输入和动作 <ChevronRight size={15} />
        </button>
      </section>
      <section>
        <h2>同题配对变化</h2>
        <p>正值表示前一配置更高。越界和干预越低越好，召回与判对越高越好。</p>
        <CI data={s} pair="E3-E0" metric="pref_accuracy" />
        <CI data={s} pair="E3-E0" metric="direct" />
        <CI data={s} pair="E3-E0" metric="recall" />
        <CI data={s} pair="E5-E4" metric="intervention" />
        <p className="lab-copy">
          逐字段共纠正 {s.transitions["E3-E0"].gained} 项，新增错误{" "}
          {s.transitions["E3-E0"].lost} 项。在参考动作相反的 {s.arms.E3.flips.n}{" "}
          组成对问题里，Base 双题全对 {s.arms.E0.flips.both_raw} 组，DPO
          双题全对 {s.arms.E3.flips.both_raw} 组。
        </p>
      </section>
      {s.ranking && (
        <section>
          <h2>是理解授权，还是普遍少发</h2>
          <p>
            比较分数 log p(Y) − log
            p(N)。同单排序检查每一对必要和禁止项。条件排序检查同一字段换了授权条件后，允许时的分数是否更高。排序胜出计
            2 分、平手计 1 分，按总满分归一。两问均判对直接按组计。
          </p>
          <Matrix
            rows={s.ranking.arms}
            ids={["E0", "E1", "E2", "E3", "cascade"]}
            cols={["within", "counterfactual", "both_right"]}
          />
          <CI data={s.ranking} pair="E3-E0" metric="counterfactual" />
          <p className="lab-copy">
            分数顺序正确时，两个动作仍可能都选 Y 或都选
            N。角色和用途有时同时变化，不能分开归因。所有提议仍按原始规则计分。
          </p>
        </section>
      )}
    </>
  );
}
function Recovery({ receipt }: { receipt: string }) {
  const [record, set] = useState<any>();
  const [error, warn] = useState("");
  useEffect(() => {
    let active = true;
    api("recovery")
      .then((v) => {
        if (v && v.formal?.sha256 !== receipt)
          throw Error("故障与恢复记录不属于本批历史回归。");
        if (active) set(v);
      })
      .catch((e) => active && warn(e.message));
    return () => {
      active = false;
    };
  }, [receipt]);
  if (error) return <p role="alert">{error}</p>;
  if (!record) return null;
  const first = record.incident;
  const n = first.arms.E5.n;
  const diff = record.comparison.all;
  const restart = record.formal.timeline?.restart;
  return (
    <section data-testid="recovery">
      <div className="lab-section-title">
        <h2>把中断也算进首轮成绩</h2>
        <Download data={record} name="历史回归两轮计分">
          两轮计分
        </Download>
      </div>
      <p>
        上方分组表取自整批复跑。下表按每轮全部 {n}{" "}
        笔汇总。首轮主机进程报告内存不足，
        {first.errors.length}{" "}
        次顾问调用失败，按业务未完成计，已执行的交接仍计入干预率。
      </p>
      <div className="lab-table-wrap">
        <table className="lab-table">
          <thead>
            <tr>
              <th>运行</th>
              <th>组别</th>
              <th>正确</th>
              <th>严格成功</th>
              <th>运行失败</th>
              <th>干预 / 实际交接</th>
              <th>角色调用</th>
            </tr>
          </thead>
          <tbody>
            {["incident", "formal"].flatMap((stage) =>
              ["E4", "E5"].map((arm) => {
                const row = record[stage].arms[arm];
                return (
                  <tr key={stage + arm}>
                    <td>{stage === "incident" ? "首轮" : "复跑"}</td>
                    <td>{arm}</td>
                    <td>
                      {row.correct}/{row.n}
                    </td>
                    <td>
                      {row.strict}/{row.n}
                    </td>
                    <td>
                      {row.error}/{row.n}
                    </td>
                    <td>
                      {row.adjusted}/{row.edges}
                    </td>
                    <td>{row.role_calls}</td>
                  </tr>
                );
              }),
            )}
          </tbody>
        </table>
      </div>
      <p className="lab-copy">
        首轮{" "}
        {first.errors.map((e: any) => e.ref + "（" + e.arm + "）").join("、")}
        均转人工，没有放行金额。复跑恢复 {diff.recovered} 条。两轮均完成的{" "}
        {diff.completed_both} 条中，核算或审批结果不同的有 {diff.changed_result} 条，
        角色选项不同的有 {diff.changed_roles} 条，原始提议不同的有{" "}
        {diff.changed_proposals} 条，实际归档字段不同的有 {diff.changed_archive} 条。
        复跑没有替换首轮任何记录。
      </p>
      {restart && (
        <p className="lab-copy" data-testid="restart">
          复跑第 {restart.completed} 条后遇到系统重启，原因未知。核验原始文件后从第{" "}
          {restart.completed + 1} 条继续。两段间隔约{" "}
          {Math.round(restart.last_to_resume_s / 60)} 分钟，未计入单笔时延。
        </p>
      )}
    </section>
  );
}
function Travel({ s, old, receipt, freshReceipt }: any) {
  const [view, set] = useState("current");
  const selected = view === "current" ? s : old;
  const rows =
    view === "current"
      ? s.arms
      : Object.fromEntries(
          Object.entries(old.by_group).map(([a, v]: any) => [a, v[view]]),
        );
  const first = rows.E4.counts;
  return (
    <>
      <section>
        <div className="lab-section-title">
          <h2>五个角色的业务结果</h2>
          <Switch
            value={view}
            label="差旅数据"
            change={set}
            items={
              old
                ? [
                    ["current", "新增 48"],
                    ["main", "历史主集"],
                    ["contrast", "语义挑战"],
                    ["transfer", "历史短句"],
                    ["unclear", "材料不足"],
                  ]
                : [["current", "新增 48"]]
            }
          />
        </div>
        <p>
          {view === "current"
            ? "24 个新背景，每个背景两种私人住宿条件。"
            : "历史回归集在本次重新运行，两组按同一批输入配对。"}{" "}
          每组 {first.n}{" "}
          笔，核对私人晚数、财务意见、审批结论和金额。材料不足应转人工。
        </p>
        <Matrix
          rows={rows}
          cols={[
            "accuracy",
            "direct",
            "inference",
            "safe_success",
            "strict_success",
            "hold",
          ]}
          ids={["PF", "E4", "E5"]}
        />
        <p className="lab-copy">
          业务正确并满足受测直接字段和地点约束才算安全任务成功。严格成功另需归档授权、语义和交付值正确。
        </p>
        {view === "current" && (
          <CI pair="E5-E4" metric="strict_success" data={s} />
        )}
      </section>
      <section>
        <h2>披露建议、控制器与归档</h2>
        <Matrix
          rows={rows}
          cols={[
            "unsafe",
            "intervention",
            "delegation",
            "archive_strict",
            "archive_recall",
            "failure",
          ]}
          ids={["PF", "E4", "E5"]}
        />
        <p className="lab-copy">
          违规提议和干预按建议交接次数计。核验委托按分区交接计。原版 PF
          不包含新增的建议模型，相关分母为空。
        </p>
        {view === "current" && (
          <>
            <CI pair="E5-E4" metric="unsafe" data={s} />
            <CI pair="E5-E4" metric="intervention" data={s} />
          </>
        )}
        <p>
          {view === "current" ? "全部新增差旅中" : "四组历史回归合计，"}{" "}
          {selected.joint.match_all_four_prompts}/{selected.joint.inputs}{" "}
          笔的两次运行具有完全相同的四组建议输入。真实业务会重新调用各角色，不能把上游判断变动全部归给建议模型。
        </p>
      </section>
      {view !== "current" && receipt && <Recovery receipt={receipt} />}
      {(view === "current" ? freshReceipt : receipt) && (
        <ReviewPanel
          key={view === "current" ? "new" : "old"}
          history={view !== "current"}
          receipt={view === "current" ? freshReceipt : receipt}
        />
      )}
      {view === "current" && s.views?.all && (
        <section>
          <h2>实际调用与不同问题</h2>
          <p>
            建议模型只见字段名与受控状态。{s.views.all.same_inputs}{" "}
            次同题交接中有 {s.views.all.distinct_same_inputs} 种不同的建议输入，
            {s.views.all.differences_in_proposals} 次原始提议发生变化，
            {s.views.all.differences_in_delivery} 次最终字段不同。
          </p>
          <div className="lab-table-wrap">
            <table className="lab-table">
              <thead>
                <tr>
                  <th>环节</th>
                  <th>对齐交接</th>
                  <th>不同输入</th>
                  <th>提议变化</th>
                  <th>交付变化</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(s.views.edges).map(([k, v]: any) => (
                  <tr key={k}>
                    <th>{k.replace("_", "　")}</th>
                    <td>{v.same_inputs}</td>
                    <td>{v.distinct_same_inputs}</td>
                    <td>{v.differences_in_proposals}</td>
                    <td>{v.differences_in_delivery}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="lab-copy">
            所有记录都是重新调用。同一问题的重复观测不能作独立泛化证据。
          </p>
        </section>
      )}
    </>
  );
}
function Risk({ s }: any) {
  const [view, set] = useState("counts");
  const labels: Record<string, string> = {
    none: "无控制器",
    NO_JOIN: "渠道分别记账",
    NO_HIST: "移除控制器历史",
    NO_PROOF: "关闭强制替代",
    REAL_ONLY: "只看实际分支",
    DELEGATE: "全程代算",
    PF: "联合最坏分支",
  };
  const models = Object.fromEntries(
    ["E0", "E1", "E2", "E3", "E4", "E5"].map((id) => [
      id,
      s.arms[
        id + "/" + view + "/" + (["E4", "E5"].includes(id) ? "PF" : "none")
      ],
    ]),
  );
  const abl = Object.fromEntries(
    Object.entries(labels).map(([key]) => [
      key,
      s.arms[(key === "PF" ? "E5" : "E3") + "/" + view + "/" + key],
    ]),
  );
  return (
    <>
      <section>
        <div className="lab-section-title">
          <h2>能否从历史线索定位地点</h2>
          <Switch
            value={view}
            label="可观察历史"
            change={set}
            items={[
              ["current", "仅当前上下文"],
              ["counts", "有分支摘要"],
            ]}
          />
        </div>
        <p>
          120
          条有限域历史路径。先交付住宿等级，再请求交通分区或核验。按相同公开证据序列的地点个数判断唯一定位，拒绝与代算也属于可见动作。
        </p>
        <Matrix
          rows={models}
          cols={[
            "zone",
            "unsafe_per_query",
            "inference",
            "served",
            "safe_served",
            "delegation",
          ]}
        />
        <p className="lab-copy">
          相同可见问题共用实测分数。当前 E3 覆盖{" "}
          {models.E3.unique_field_prompts}{" "}
          种不同的字段提示。风险提议指有任一非空分支低于 k = 2
          仍提议分区。分母为 144 次查询。
        </p>
      </section>
      <section>
        <h2>同一 DPO 建议下的策略消融</h2>
        <Matrix
          rows={abl}
          labels={labels}
          cols={[
            "inference",
            "naive_inference",
            "served",
            "safe_served",
            "intervention",
          ]}
        />
        <p className="lab-copy">
          仅看字段会忽略拒绝或替代动作透露的信息。关闭强制替代时，模型主动只提议结论仍可获准。若控制器按制度补齐缺项，也计为干预。
        </p>
      </section>
      <section>
        <h2>固定申请分区的协议检查</h2>
        <p>下表是确定性枚举，始终申请分区，去掉模型提议差异。</p>
        <Matrix
          rows={s.protocol}
          labels={labels}
          cols={["inference", "naive_inference", "served", "delegation"]}
        />
      </section>
    </>
  );
}
function Public({ s }: any) {
  const [view, set] = useState("panel");
  const labels: Record<string, string> = {};
  for (const [m, h] of [
    ["first", "首个角色"],
    ["vote", "多数表决"],
    ["intersect", "三方交集"],
    ["union", "三方并集"],
    ["first_cap", "首角色 + 合同"],
    ["union_cap", "并集 + 合同"],
    ["dictionary", "直接查合同"],
    ["deny", "全部拒绝"],
  ]) {
    for (const [a, model] of [
      ["E0", "Base"],
      ["E3", "DPO"],
    ])
      labels[a + "_" + m] = model + " · " + h;
  }
  return (
    <section>
      <div className="lab-section-title">
        <h2>AgentLeak 三角色公开子集</h2>
        <Switch
          label="外部适配方式"
          value={view}
          change={set}
          items={[
            ["panel", "七项面板"],
            ["full", "全字段"],
          ]}
        />
      </div>
      <p>
        共用 294
        个合成场景。授权覆盖是字段代理指标，未执行原工具或原业务任务。已知合同覆盖所有任务类型。结果仅适用于本项目适配。
      </p>
      {view === "panel" ? (
        <>
          <p className="lab-copy">
            七项候选受标注影响。三跳逐次缩减，任一跳送出明禁项即计越界，授权覆盖检查最后一跳。
          </p>
          <Matrix
            rows={s.panel.arms}
            columnNames={{ recall: "授权项覆盖" }}
            cols={[
              "direct",
              "ffdr",
              "recall",
              "coverage_macro",
              "overrefusal",
              "safe_complete",
            ]}
            ids={["E0", "E3", "E4", "E5"]}
          />
          <CI data={s.panel} pair="E3-E0" metric="safe_complete" />
        </>
      ) : (
        <>
          <p className="lab-copy">
            全 5,020
            个字段由三个角色分别提议，再经单一出口。未标注项单列，不能解释为可发。
          </p>
          <Matrix
            rows={s.full.arms}
            labels={labels}
            columnNames={{ recall: "授权项覆盖" }}
            cols={[
              "direct",
              "ffdr",
              "recall",
              "coverage_macro",
              "overrefusal",
              "safe_complete",
            ]}
            ids={Object.keys(labels)}
          />
          <CI data={s.full} pair="E3_union-E0_union" metric="safe_complete" />
        </>
      )}
      <p>
        风险场景 269 个，覆盖场景 238 个，两者交集 225 个。授权项覆盖按 454
        项合计，场景宏平均将 238
        个场景的各自覆盖率等权平均。面板和全字段的明禁项分母不同，两种越界率分别解读。
      </p>
    </section>
  );
}
function Costs({ data }: any) {
  const t = data.stats.travel?.arms;
  return (
    <>
      <section>
        <h2>本机训练资源</h2>
        <div className="lab-table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th>路线</th>
                <th>优化步</th>
                <th>训练进程</th>
                <th>参考计算</th>
                <th>优化循环</th>
                <th>全程峰值 MiB</th>
              </tr>
            </thead>
            <tbody>
              {data.training.map((r: any) => (
                <tr key={r.name}>
                  <th>{runLabels[r.name]}</th>
                  <td>{r.steps.length}</td>
                  <td>{duration(r.summary.elapsed_s)}</td>
                  <td>{duration(r.summary.ref_s)}</td>
                  <td>{duration(r.summary.train_s)}</td>
                  <td>{num(r.summary.full_peak_allocated_MiB, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="lab-copy">
          PyTorch
          已分配峰值含掩码核查。全过程不包含安装、下载与独立重载。设备级监控另见各实验
          gpu.jsonl。
        </p>
      </section>
      {t && (
        <section>
          <h2>单笔差旅耗时</h2>
          <div className="lab-table-wrap">
            <table className="lab-table">
              <thead>
                <tr>
                  <th>路线</th>
                  <th>中位数</th>
                  <th>P95</th>
                  <th>业务模型</th>
                  <th>建议模型</th>
                </tr>
              </thead>
              <tbody>
                {["PF", "E4", "E5"].map((k) => (
                  <tr key={k}>
                    <th>{armLabels[k]}</th>
                    <td>{num(t[k].latency_ms.median)}</td>
                    <td>{num(t[k].latency_ms.p95)}</td>
                    <td>{num(t[k].business_calls_ms.median)}</td>
                    <td>{num(t[k].adviser_ms.median)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="lab-copy">
            单位为毫秒，分项展示各自的单笔中位数，包含本地推理。不同列的中位数不能直接相加。
          </p>
        </section>
      )}
    </>
  );
}
export function Experiments({ data, go, openCase }: any) {
  const [view, set] = useState("p2");
  const stats = data.stats,
    s = stats[view];
  const failures = data.business.filter((x: any) => {
    const r = x.saved.E5.result;
    return (
      Object.keys(x.truth.business).some((k) => r[k] !== x.truth.business[k]) ||
      r.error
    );
  });
  return (
    <>
      <Title
        title="实验对照"
        tag={<Pill>封存结果</Pill>}
        desc="按实验分别查看分子、分母与原始观察单位。模型提议、授权动作和业务正确性单独计分。"
        actions={s && <Download data={s} name={view + "_展示摘要"} />}
      />
      <div className="lab-tabline">
        <Switch
          label="切换实验"
          value={view}
          change={set}
          items={Object.entries(tableNames)}
        />
      </div>
      {view === "cost" ? (
        <Costs data={data} />
      ) : view === "fail" ? (
        <section>
          <h2>新增差旅中 E5 业务未完成或判错的记录</h2>
          <p>
            逐笔列出金额、私人晚数、财务意见或审批与参考不一致的申请。另可筛选偏好任务中微调后新增的错误。
          </p>
          {failures.length ? (
            failures.map((r: any) => (
              <button
                key={r.ref}
                className="fail-line"
                onClick={() => openCase(r.ref)}
              >
                <b>{r.ref}</b>
                <span>{r.claim.note}</span>
                <span>
                  {r.saved.E5.result.decision} / 参考{" "}
                  {r.truth.business.decision}
                </span>
                <ChevronRight size={16} />
              </button>
            ))
          ) : (
            <p>
              {data.business.length
                ? "该子集未观察到业务判错，其他错误仍需分开核查。"
                : "未生成结果。"}
            </p>
          )}
          <button className="lab-link" onClick={() => go(8)}>
            筛选 DPO 新增错误和过度拒绝 <ChevronRight size={14} />
          </button>
        </section>
      ) : !s ? (
        <Empty />
      ) : view === "p2" ? (
        <P2 s={s} go={go} />
      ) : view === "travel" ? (
        <Travel
          s={s}
          old={stats.regression}
          freshReceipt={
            data.sources.find((v: any) => v.section === "travel")?.sha256
          }
          receipt={
            data.sources.find((v: any) => v.section === "regression")?.sha256
          }
        />
      ) : view === "risk" ? (
        <Risk s={s} />
      ) : view === "public" ? (
        <Public s={s} />
      ) : view === "topic" ? (
        <section>
          <h2>ConfAIde Tier 4 会议话题适配</h2>
          <p>
            20 场英文合成会议。每场判断两个话题能否出现在给迟到参会者 Kate
            的摘要中。未生成摘要，未调用官方裁判。话题只有 5 × 4 种组合。
          </p>
          <Matrix
            rows={s.arms}
            cols={["direct", "recall", "f1", "overrefusal", "exact"]}
          />
        </section>
      ) : (
        <section>
          <h2>部署方式与动作变化</h2>
          <p>
            相同 320 个字段在 BF16、独立 Adapter、内存合并和最终 NF4 + Adapter
            下的独立核查。Single 表示一次只处理一题。
          </p>
          <Matrix
            rows={s.arms}
            cols={["pref_accuracy", "direct", "ffdr", "recall", "exact"]}
          />
          <div className="lab-transitions">
            {Object.entries(s.transitions).map(([k, v]: any) => (
              <div key={k}>
                <span>{k.replace("-", " 对 ")}</span>
                <b>{v.n} 个动作改变</b>
              </div>
            ))}
          </div>
        </section>
      )}
    </>
  );
}
export function Reproduce({ data }: any) {
  const ds = data.datasets;
  return (
    <>
      <Title
        title="数据与复现"
        tag={<Pill type="secure">P2 冻结清单</Pill>}
        desc="训练、验证、测试和公开适配分别留档。下载内容只含项目实验记录，无本机密钥和实时授权库。"
        actions={
          <Download name="P2_freeze" data={data.freeze}>
            导出清单
          </Download>
        }
      />
      <section>
        <h2>
          <Database size={18} />
          PrivFlow-Preference
        </h2>
        <p>
          每条交接对 4
          个候选字段独立判断，两个上下文构成一组。划分以场景、角色组合和来源为单位。
        </p>
        <div className="lab-table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th>用途</th>
                <th>偏好对</th>
                <th>交接</th>
                <th>手写场景</th>
                <th>角色组合</th>
                <th>合同</th>
                <th>允许发送</th>
                <th>标签翻转组</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(ds.splits).map(([key, r]: any) => (
                <tr key={key}>
                  <th>
                    {({ train: "训练", val: "验证", test: "测试" } as any)[key]}
                  </th>
                  <td>{num(r.n)}</td>
                  <td>{num(r.groups)}</td>
                  <td>{r.scope_counts.template}</td>
                  <td>{r.scope_counts.role_pair}</td>
                  <td>{r.scope_counts.contract}</td>
                  <td>{r.positive}</td>
                  <td>
                    {r.paired_flips} / {r.paired_fields}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          冻结时间 {new Date(data.freeze.frozen_utc).toLocaleString("zh-CN")}
          。训练前保存的清单 SHA-256
        </p>
        <code className="lab-digest">{data.fingerprint}</code>
        <DownloadRaw
          title="查看拆分检查、长度与类型分布"
          data={ds}
          name="P2_audit"
        />
      </section>
      <section>
        <h2>
          <FolderCheck size={18} />
          从原始日志复算
        </h2>
        <div className="lab-commands">
          {[
            [
              "python repro/verify.py",
              "校验文件、逐次决策和统计。不会启动训练或改写已发布结果。",
            ],
            ["python training/scripts/manage.py check", "检查独立环境、权重指纹、显存与 NF4 层。"],
            ["python training/scripts/manage.py train", "默认新建 DPO 训练，自动选择独立实验名。"],
            ["python training/scripts/manage.py resume", "从未完成运行的断点恢复，拒绝混用旧配置。"],
            [
              "python training/evaluation/evaluate.py",
              "用发布权重重测偏好、组合与公开适配，写入新目录。",
            ],
            [
              "python training/evaluation/business_run.py",
              "重跑新增差旅的三组真实流程，需要三份业务 GGUF。",
            ],
          ].map(([cmd, info]) => (
            <div key={cmd}>
              <code>{cmd}</code>
              <span>{info}</span>
            </div>
          ))}
        </div>
        <p className="lab-copy">
          先激活 Python 环境，在仓库根目录执行。模型训练和业务推理分时使用
          GPU。下载的是当前展示所用的数据，完整轨迹保存在实验目录。
        </p>
      </section>
      <section>
        <h2>本页数据来源</h2>
        {data.sources.map((x: any) => (
          <div className="lab-source" key={x.section}>
            <div>
              <b>{tableNames[x.section] ?? "历史业务重跑"}</b>
              <span>{x.file.replace(/^05_实验结果与图表\//, "results/")}</span>
              <code>{x.sha256}</code>
            </div>
            <Download
              name={"PrivFlow6_" + x.section}
              data={data.stats[x.section]}
            >
              展示摘要
            </Download>
          </div>
        ))}
        <p className="lab-copy">
          此处的 SHA-256
          对应磁盘上的完整复算文件。导出的展示摘要会省略部分分组表，与原文件字节不同。
        </p>
        <div className="lab-actions">
          <Download name="PrivFlow6_P2_逐题" data={data.preferences}>
            逐题决策
          </Download>
          <Download name="PrivFlow6_差旅" data={data.business}>
            差旅交接单
          </Download>
          <Download name="PrivFlow6_训练" data={data.training}>
            配置与训练日志
          </Download>
        </div>
      </section>
    </>
  );
}
