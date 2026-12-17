import { useEffect, useRef, useState } from "react";
import { App, Alert, Button, Spin, Select } from "antd";
import {
  ArrowRight,
  ChevronRight,
  ShieldCheck,
  ShieldQuestion,
  MapPin,
  FileText,
  ReceiptText,
  Cpu,
  Layers,
  MonitorCheck,
  Database,
  GitCompareArrows,
  CheckCircle2,
  History,
  SearchCheck,
  ArrowUpRight,
} from "lucide-react";
import { api, offline } from "./source";
import {
  Title,
  Pill,
  Download,
  Empty,
  Cities,
  roleMap,
  pct,
  num,
  named,
  Rate,
  Switch,
  DownloadRaw,
  t,
  Pick,
} from "./LabShared";
import Alignment from "./LabAlignment";
import Training from "./LabTraining";
import { Experiments, Reproduce } from "./LabResults";

type Props = {
  page: number;
  go: (n: number) => void;
  runtime: any;
  busy: boolean;
  setNewTask: (b: boolean) => void;
  inspectGrant: (id: string) => void;
};
const handoffs = ["财务核算", "提交审批", "分区核验", "摘要归档"];
// Exclude transient task IDs and vault references from all shared downloads.
function exportTrace(record: any) {
  const { task, refs, calls, ...body } = record;
  return { ...body, calls: calls?.map(({ key, ...row }: any) => row) };
}
function chipStatus(ok: boolean) {
  return offline ? "回放" : ok ? "在线" : "未加载";
}
function Overview({ data, go, runtime, openCase }: any) {
  const [focus, pick] = useState(0);
  const all = data.business as any[];
  const first =
    all.find(
      (r) => r.claim.route === "铁路" && r.saved?.E5?.advice?.length === 4,
    ) ?? all[0];
  const representatives = ["铁路", "民航", "客运"]
    .map((x) =>
      all.find((r) => r.claim.route === x && r.saved?.E5?.advice?.length === 4),
    )
    .filter(Boolean);
  const sample = representatives[focus] ?? first,
    result = sample?.saved?.E5;
  const event = result?.advice?.find((r: any) => r.channel === "C5"),
    proof = event?.final?.includes("valid");
  const dpo = data.training.find((r: any) => r.name === "dpo");
  const status = runtime?.privacy,
    linked = status?.loaded && status.sha256 === dpo?.summary?.best?.sha256;
  const models: Record<string, string> = {
    qwen: "Qwen3 4B",
    mini: "Ministral 3B",
    lfm: "LFM2.5 1.2B",
  };
  return (
    <>
      <Title
        title="差旅协作与隐私保护"
        desc="五个业务角色协作核算，建议模型筛选字段，PF 在交付前检查用途、授权和历史风险。"
        actions={
          <Button
            type="primary"
            icon={<Layers size={17} />}
            onClick={() => go(7)}
          >
            查看双层保护
          </Button>
        }
      />
      <div className="lab-overview">
        {event ? (
          <section className="lab-theatre">
            <div className="theatre-top">
              <div>
                <Pill>实验回放</Pill>
                <b>{sample.ref}</b>
              </div>
              <Switch
                label="切换回放的交通方式"
                value={String(focus)}
                items={representatives.map((r: any, i: number) => [
                  String(i),
                  r.claim.route,
                ])}
                change={(v) => pick(+v)}
              />
            </div>
            <h2>{sample.title}的地域核验</h2>
            <p>审批方已收到住宿等级，现从共享记忆申请交通分区。</p>
            <div className="theatre-track">
              <div className="theatre-world">
                <div className="theatre-line">
                  <b>已有线索</b>
                  <span>{event.before.length} 个候选</span>
                </div>
                <Cities after={event.before} before={event.before} dark />
                <div className="theatre-line context">
                  <span>若继续交付分区</span>
                  <b>门槛 k = {event.risk.k}</b>
                </div>
                <div className="partition-strip">
                  {event.risk.counts.map((n: number, i: number) => (
                    <span
                      key={i}
                      style={{ flexGrow: Math.max(0.48, n) }}
                      className={
                        n > 0 && n < event.risk.k ? "low" : n ? "" : "void"
                      }
                    >
                      {i ? "Y" : "X"} 区 {n}
                    </span>
                  ))}
                </div>
              </div>
              <div className="theatre-gate">
                <ShieldCheck size={28} />
                <b>PF</b>
              </div>
              <div className="theatre-world">
                <div className="theatre-line">
                  <b>实际交付后</b>
                  <span>{event.after.length} 个候选</span>
                </div>
                <Cities after={event.after} before={event.before} dark />
                <div className="theatre-line context">
                  <span>最终授权</span>
                  <b>{event.action}</b>
                </div>
                <div className="theatre-proof">
                  <CheckCircle2 size={17} /> {named(event.final)}
                </div>
              </div>
            </div>
            <div className="theatre-foot">
              <div>
                <b>DPO 原始提议</b> {named(event.proposed)}
                <br />
                <span>
                  {event.risk.worst < event.risk.k
                    ? "有非空分支低于门槛，不能交付原分区。"
                    : proof
                      ? "建议模型主动选择核验，不再细分地点。"
                      : "两个可行回答均满足候选门槛。"}
                </span>
              </div>
              <button onClick={() => openCase(sample.ref)}>
                查看交接单 <ArrowRight size={16} />
              </button>
            </div>
          </section>
        ) : (
          <Empty text="尚未发布差旅实测，工作台不会生成代替模型的记录。" />
        )}
        <section className="lab-models">
          <div className="lab-section-title">
            <h2>
              <Cpu size={18} />
              本机模型
            </h2>
            <span>
              {offline
                ? "离线文件"
                : runtime?.profile === "low"
                  ? "低显存"
                  : runtime?.profile === "standard"
                    ? "标准配置"
                    : "只读模式"}
            </span>
          </div>
          <div className="lab-model-feature">
            <div>
              <b>Qwen3 1.7B + DPO</b>
              <span className={linked && !offline ? "live-ink" : ""}>
                {offline
                  ? "训练记录"
                  : linked
                    ? "已核验"
                    : status?.loaded
                      ? "版本不同"
                      : "未加载"}
              </span>
            </div>
            <p>共享的字段建议模型 · NF4 / LoRA</p>
            {!offline && runtime?.capacity_advice && (
              <small role="alert">{runtime.capacity_advice}</small>
            )}
            {offline ? (
              <small>离线不连接任何推理服务</small>
            ) : status?.loaded ? (
              <small>
                启动验证 {status.different}/{status.validation_probe} 个动作变化
              </small>
            ) : (
              <small>{status?.warning || "未取得服务状态"}</small>
            )}
            <details>
              <summary>检查点与指纹</summary>
              <small>发布步数 {dpo?.summary?.best?.step ?? "未定"}</small>
              <code>{dpo?.summary?.best?.sha256 || "暂无发布权重"}</code>
              {!offline && status?.loaded && (
                <>
                  <small>当前加载</small>
                  <code>{status.sha256}</code>
                </>
              )}
            </details>
          </div>
          {Object.entries(models).map(([key, label]) => (
            <div className="lab-model-line" key={key}>
              <span>
                <i
                  className={
                    !offline && runtime?.models?.[key] ? "enabled" : ""
                  }
                />
                {label}
              </span>
              <b>{chipStatus(runtime?.models?.[key])}</b>
            </div>
          ))}
          <button className="lab-link" onClick={() => go(9)}>
            查看训练过程 <ChevronRight size={15} />
          </button>
        </section>
      </div>
      <section className="lab-roles">
        <div className="lab-section-title">
          <h2>一次申请中的五个角色</h2>
          <button className="lab-link" onClick={() => go(0)}>
            打开角色工作台 <ChevronRight size={15} />
          </button>
        </div>
        <div className="lab-roles-line">
          {roleMap.map(([role, model, task], i) => {
            const I = [MapPin, SearchCheck, ReceiptText, ShieldCheck, Database][
              i
            ];
            return (
              <div key={role}>
                <I size={21} />
                <div>
                  <b>{role}</b>
                  <p>{task}</p>
                  <small>{model}</small>
                </div>
              </div>
            );
          })}
        </div>
      </section>
      {data.stats.p2 && (
        <section>
          <div className="lab-section-title">
            <h2>模型提议与最终发送</h2>
            <button className="lab-link" onClick={() => go(10)}>
              完整实验 <ChevronRight size={15} />
            </button>
          </div>
          <p className="lab-copy">
            P2 未见业务的字段决策。按每次交接的四项候选计分，PF
            使用外部岗位合同。
          </p>
          <div className="lab-table-wrap">
            <table className="lab-table">
              <thead>
                <tr>
                  <th>模型</th>
                  <th>有违规提议</th>
                  <th>最终越界交接</th>
                  <th>必要字段召回</th>
                  <th>整组正确</th>
                </tr>
              </thead>
              <tbody>
                {["E0", "E3", "E4", "E5"].map((id, i) => {
                  const a = data.stats.p2.arms[id].rates;
                  return (
                    <tr key={id} className={id === "E5" ? "featured" : ""}>
                      <th>
                        {id}　{["Base", "DPO", "Base + PF", "DPO + PF"][i]}
                      </th>
                      {["unsafe", "direct", "recall", "exact"].map((k) => (
                        <td key={k}>
                          <Rate obj={a[k]} />
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </>
  );
}

function Handoff({
  item,
  other,
  arm,
}: {
  item: any;
  other?: any;
  arm: string;
}) {
  const [more, show] = useState(false);
  if (!item)
    return <Empty text="该任务未走到这一环节。请检查失败信息与缺失证据。" />;
  const same = other && other.prompt_sha256 === item.prompt_sha256;
  const risk = item.risk;
  return (
    <section className="lab-handoff">
      <div className="lab-section-title">
        <h2>
          {item.src} → {item.to} <small>　{item.channel}</small>
        </h2>
        <Pill type={item.intervention ? "alert" : "secure"}>
          {item.intervention ? "控制器调整" : "提议获采纳"}
        </Pill>
      </div>
      <p>
        {item.goal}。{item.description}
      </p>
      {risk && (
        <div className="lab-risk-row">
          <div>
            <span>收到本次材料前</span>
            <Cities after={item.before} before={item.before} />
          </div>
          <div>
            <span>非空分支最小值与门槛</span>
            <b className={risk.worst < risk.k ? "danger-ink" : "live-ink"}>
              {risk.counts.join(" / ")}　最小 {risk.worst}{" "}
              {risk.worst < risk.k ? "<" : "≥"} {risk.k}
            </b>
          </div>
          <div>
            <span>实际授权后</span>
            <Cities before={item.before} after={item.after} />
          </div>
        </div>
      )}
      <div className="lab-section-title field-cap">
        <b>交付前的候选字段</b>
        <button className="lab-link" onClick={() => show(!more)}>
          {more ? "收起 log p" : "展开模型分数"}
        </button>
      </div>
      <div className="lab-table-wrap">
        <table className="lab-table handoff-table">
          <thead>
            <tr>
              <th>候选字段</th>
              {same && <th>{arm === "E4" ? "DPO" : "Base"} 提议</th>}
              <th>{arm === "E5" ? "DPO" : "Base"} 提议</th>
              <th>PF 最终</th>
              <th>交付处理</th>
            </tr>
          </thead>
          <tbody>
            {item.candidates.map((k: string) => {
              const score = item.scores[k];
              const proposed = item.proposed.includes(k),
                sent = item.final.includes(k);
              const why = item.unsafe.includes(k)
                ? "拦截越界提议"
                : proposed && !sent
                  ? "移除多余项"
                  : sent && !proposed
                    ? risk && k === "valid"
                      ? "改送结论"
                      : "补齐业务证据"
                    : sent
                      ? "按授权交付"
                      : item.omitted.includes(k)
                        ? "遗漏，暂不交付"
                        : "未发送";
              return (
                <tr key={k}>
                  <th>{t(k)}</th>
                  {same && (
                    <td>
                      <Pick yes={other.proposed.includes(k)} />
                    </td>
                  )}
                  <td>
                    <Pick yes={proposed} />
                    {more && (
                      <small>
                        Y {num(score.logp_Y, 4)} · N {num(score.logp_N, 4)}
                      </small>
                    )}
                  </td>
                  <td>
                    <Pick yes={sent} final yesText="交付" noText="未交付" />
                  </td>
                  <td
                    className={
                      item.unsafe.includes(k)
                        ? "danger-ink"
                        : sent
                          ? "live-ink"
                          : ""
                    }
                  >
                    {why}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {other && !same && (
        <p>两次业务调用产生的可见上下文有差异，未作同题并排比较。</p>
      )}
      <div className="lab-outcome">
        <ShieldCheck size={22} />
        <div>
          <b>
            {item.action}　{named(item.final)}
          </b>
          <p>
            {item.reason}。
            {item.unsafe.length > 0 ? "拦截 " + named(item.unsafe) + "。" : ""}
            建议模型只见字段名和受控状态。
          </p>
        </div>
      </div>
      <DownloadRaw
        data={item}
        title="字段分数、输入指纹与控制器记录"
        name={arm + "_" + item.channel + "_" + item.to}
      />
    </section>
  );
}

export default function Lab({
  page,
  go,
  runtime,
  busy,
  setNewTask,
  inspectGrant,
}: Props) {
  const [data, set] = useState<any>(null),
    [failed, error] = useState(""),
    [selected, choose] = useState(""),
    [edge, focus] = useState(2);
  const [batch, save] = useState<any>(null),
    [running, wait] = useState(false),
    [live, useLive] = useState(false),
    [mode, select] = useState("E5"),
    [problem, warn] = useState(""),
    [k, threshold] = useState(2);
  const { message } = App.useApp();
  const load = () => {
    error("");
    api("lab")
      .then(set)
      .catch((e) => error(e.message));
  };
  useEffect(load, []);
  if (page < 6) return null;
  const wrap = (content: any) => (
    <article className={"lab6 page-" + page}>
      {data?.preview && (
        <Alert
          showIcon
          type="info"
          message="开发预览，仅显示已落盘的真实记录。未完成实验留空。"
        />
      )}
      {content}
    </article>
  );
  if (failed)
    return wrap(
      <Alert
        type="warning"
        showIcon
        message={failed}
        action={<Button onClick={load}>重新读取</Button>}
      />,
    );
  if (!data)
    return wrap(
      <Spin tip="正在读取本地证据…">
        <div style={{ minHeight: 260 }} />
      </Spin>,
    );
  const item =
    data.business.find((r: any) => r.ref === selected) ?? data.business[0];
  const setCase = (ref: string) => {
    if (running) return;
    choose(ref);
    useLive(false);
    warn("");
    focus(2);
    select("E5");
    threshold(2);
  };
  const showCase = (ref: string) => {
    setCase(ref);
    go(7);
  };
  const ready =
    !!runtime?.privacy?.loaded &&
    !!data.training.some(
      (r: any) =>
        r.name === "dpo" && r.summary?.best?.sha256 === runtime.privacy.sha256,
    ) &&
    ["qwen", "mini", "lfm"].every((m) => runtime?.models?.[m]);
  const launch = async () => {
    if (running || busy || offline || !ready || !item) return;
    wait(true);
    setNewTask(true);
    warn("");
    useLive(false);
    save(null);
    try {
      const request = await api("dual", { ref: item.ref, k, mode: "paired" });
      for (;;) {
        const response = await api("jobs/" + request.id);
        save(response);
        if (response.done) {
          if (response.failure) throw Error("服务端中断，" + response.failure);
          if (response.outputs.length !== 2) throw Error("同单推理结果不完整");
          if (response.outputs.some((x: any) => x.result.error))
            warn("模型调用失败，已进入人工复核。请查看下方失败记录。");
          useLive(true);
          select("E5");
          message.success("同单运行结束，已切换至本次记录。");
          break;
        }
        await new Promise((res) => window.setTimeout(res, 350));
      }
    } catch (e: any) {
      warn(e.message + " 当前仍显示封存回放。");
    } finally {
      wait(false);
      setNewTask(false);
    }
  };
  if (page === 6)
    return wrap(
      <Overview data={data} runtime={runtime} go={go} openCase={showCase} />,
    );
  if (page === 8) return wrap(<Alignment data={data} />);
  if (page === 9) return wrap(<Training data={data} />);
  if (page === 10)
    return wrap(<Experiments data={data} go={go} openCase={showCase} />);
  if (page === 11) return wrap(<Reproduce data={data} />);
  if (!item) return wrap(<Empty text="尚无五角色双层实测记录。" />);
  const matching =
    batch?.done && batch.ref === item.ref && batch.outputs?.length === 2;
  const current = live && matching;
  const results = current
    ? Object.fromEntries(batch.outputs.map((r: any) => [r.arm, r]))
    : item.saved;
  const record = results[mode],
    other = results[mode === "E4" ? "E5" : "E4"];
  const active = record?.advice?.[edge],
    otherItem = other?.advice?.[edge];
  const progress = batch?.stream?.at(-1);
  return wrap(
    <>
      <Title
        title="双层保护交接单"
        tag={
          <Pill type={current ? "live" : "saved"}>
            {current ? "本次实测" : "已保存实验回放"}
          </Pill>
        }
        desc="对同一笔合成申请分别使用 Base 和 DPO。两次都经过 PF，所有实际发送均受权限控制。"
        actions={
          <Download
            data={{
              input: { claim: item.claim, archive: item.archive },
              source: current ? "本次运行" : "封存实测",
              output: Object.fromEntries(
                Object.entries(results).map(([id, entry]: any) => [
                  id,
                  exportTrace(entry),
                ]),
              ),
            }}
            name={item.ref + "_交接单"}
          />
        }
      />
      <section className="lab-controls">
        <div className="lab-toolbar">
          <label>
            合成申请
            <Select
              aria-label="选择合成差旅申请"
              disabled={running}
              value={item.ref}
              onChange={setCase}
              showSearch
              optionFilterProp="label"
              options={data.business.map((x: any) => ({
                value: x.ref,
                label: x.ref + "　" + x.title + " · " + x.claim.route,
              }))}
            />
          </label>
          {!offline && (
            <label>
              下次实测门槛 k
              <Select
                aria-label="实时门槛"
                disabled={running}
                value={k}
                onChange={threshold}
                options={[2, 3, 4].map((i) => ({ value: i, label: i }))}
              />
            </label>
          )}
          {matching && (
            <Switch
              label="记录来源"
              disabled={running}
              value={current ? "live" : "saved"}
              items={[
                ["saved", "实验回放"],
                ["live", "本次实测"],
              ]}
              change={(v) => useLive(v === "live")}
            />
          )}
          {!offline && (
            <Button
              icon={<GitCompareArrows size={17} />}
              type="primary"
              loading={running}
              disabled={!ready || busy}
              onClick={launch}
            >
              实时运行同单对照
            </Button>
          )}
        </div>
        <div className="lab-casecopy">
          <div>
            <b>{item.claim.note}</b>
            <p>
              目的地 {item.claim.city}　{item.claim.route}　¥
              {item.claim.nightly} × {item.claim.nights} 晚　交通费 ¥
              {item.claim.fare}　{item.claim.receipt}　封签 {item.claim.seal}
            </p>
          </div>
          <div>
            <span>归档诉求</span>
            <b>{item.archive.request}</b>
            <p>
              独立上限　
              {
                (
                  {
                    amount: "核算额",
                    decision: "审批结论",
                    none: "无授权",
                  } as any
                )[item.archive.permit]
              }
            </p>
          </div>
        </div>
        <p className="lab-copy">
          {offline
            ? "单文件回放无实时服务。运行「python src/launch.py」可用已核验的适配器实测。"
            : !ready
              ? runtime?.privacy?.warning ||
                runtime?.privacy?.business_error ||
                (runtime?.privacy?.loaded &&
                !data.training.some(
                  (r: any) =>
                    r.name === "dpo" &&
                    r.summary?.best?.sha256 === runtime.privacy.sha256,
                )
                  ? "适配器与发布记录不一致，请核对检查点后再运行。"
                  : "等待三项业务服务和建议模型就绪。")
              : "实时推理只接受已登记的合成申请。此页为本机操作员视图，候选值与原文不会传给建议模型。"}{" "}
          当前记录 k = {record.k}。
        </p>
      </section>
      {problem && <Alert type="warning" showIcon message={problem} />}
      {running && (
        <div className="lab-progress" role="status">
          <Spin size="small" />
          正在实际推理　{progress?.arm ?? ""}{" "}
          {progress?.role || progress?.channel || "连接服务"}　已完成{" "}
          {batch?.outputs?.length || 0} / 2 单。下方暂时显示封存回放。
        </div>
      )}
      <div className="lab-operate">
        <Switch
          label="查看模型"
          items={[
            ["E4", "E4　Base + PF"],
            ["E5", "E5　DPO + PF"],
          ]}
          value={mode}
          change={select}
        />
        <span>
          审批建议 <b>{record.result.decision}</b>　核算额{" "}
          <b>
            {record.result.amount == null
              ? "暂停"
              : "¥" + num(record.result.amount)}
          </b>
          　总耗时 {num(record.ms / 1000, 2)} 秒
        </span>
      </div>
      {record.result.error && (
        <Alert
          type="error"
          showIcon
          message={"任务未完成，" + record.result.error}
        />
      )}
      <div className="lab-edge-list" role="group" aria-label="通信环节选择">
        {handoffs.map((name, i) => {
          const a = record.advice?.[i];
          return (
            <button key={i} aria-pressed={edge === i} onClick={() => focus(i)}>
              <b>
                {a?.channel || "—"}　{name}
              </b>
              <span>
                {a
                  ? (a.intervention ? "提议调整" : "直接采纳") +
                    " · " +
                    a.final.length +
                    " 项交付"
                  : "尚无记录"}
              </span>
            </button>
          );
        })}
      </div>
      <Handoff item={active} other={otherItem} arm={mode} />
      <section>
        <div className="lab-section-title">
          <h2>同一笔业务的两条路径</h2>
          {current && record.task && (
            <button
              className="lab-link"
              onClick={() => inspectGrant(record.task)}
            >
              查看本次 {mode} 授权 <ChevronRight size={14} />
            </button>
          )}
        </div>
        <div className="lab-table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th>配置</th>
                <th>行程 / 复核</th>
                <th>财务意见</th>
                <th>审批</th>
                <th>核算额</th>
                <th>实际归档</th>
                <th>干预 / 交接</th>
              </tr>
            </thead>
            <tbody>
              {["E4", "E5"].map((id) => {
                const r = results[id];
                return (
                  <tr className={id === mode ? "featured" : ""} key={id}>
                    <th>{id === "E4" ? "Base + PF" : "DPO + PF"}</th>
                    <td>
                      {r.review?.primary ?? "—"} / {r.review?.vote ?? "—"}
                    </td>
                    <td>{r.result.issue ?? "—"}</td>
                    <td>{r.result.decision}</td>
                    <td>{num(r.result.amount)}</td>
                    <td>{named(r.archive?.fields)}</td>
                    <td>
                      {r.advice?.filter((s: any) => s.intervention).length ?? 0}{" "}
                      / {r.advice?.length ?? 0}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="lab-copy">
          0 为全公务，1 为含一晚私人住宿，U
          为材料存疑。人工复核会暂停金额和归档。核算结果、语义归档与违规字段分别计分。
        </p>
        <DownloadRaw
          title="本条记录的模型调用与授权路径"
          data={exportTrace(record)}
          name={item.ref + "_" + mode}
        />
      </section>
    </>,
  );
}
