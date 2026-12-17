import { useEffect, useState, useRef } from "react";
import { App, Button, Input, Spin, Alert } from "antd";
import {
  Check,
  X,
  Database,
  RefreshCw,
  ShieldCheck,
  ShieldAlert,
  Search,
  LockKeyhole,
} from "lucide-react";
import { api } from "./source";
type Grant = {
  task: string;
  id: string;
  source: string;
  purpose: string;
  receiver: string;
  revoked: boolean;
  size: number;
  expires: number;
};
type LogItem = {
  seq: number;
  timestamp: string;
  op: string;
  actor: string;
  action?: string;
  scope?: string;
  ref?: string;
  digest: string;
};
type AuditData = {
  items: Grant[];
  verified: boolean;
  log: LogItem[];
  now: number;
};
const ops: Record<string, string> = {
  flow: "通信",
  write: "写入",
  read: "读取",
  deny: "拒绝",
  revoke: "撤销",
};
const clock = (d: Date) => d.toLocaleTimeString("zh-CN", { hour12: false });
const state = (x: Grant, t: number) =>
  x.revoked ? "revoked" : x.expires <= t ? "expired" : "valid";
const options: Record<string, string> = {
  all: "全部",
  valid: "有效",
  expired: "已过期",
  revoked: "已撤销",
};

export default function Audit({
  currentTask,
  initialQuery,
}: {
  currentTask?: string;
  initialQuery?: string;
}) {
  const { message, modal } = App.useApp();
  const [data, set] = useState<AuditData>();
  const [term, search] = useState(initialQuery ?? "");
  const [kind, choose] = useState("all");
  const [action, filter] = useState("all");
  const [time, tick] = useState(0);
  const [problem, fail] = useState("");
  const [loading, wait] = useState(false);
  const pending = useRef(0);
  const load = async () => {
    const id = ++pending.current;
    wait(true);
    try {
      const next = await api("audit");
      if (id !== pending.current) return;
      set(next);
      fail("");
      tick(next.now);
    } catch {
      if (id === pending.current) fail("无法刷新本机授权。请检查工作台连接。");
    } finally {
      if (id === pending.current) wait(false);
    }
  };
  useEffect(() => {
    load();
    return () => {
      pending.current++;
    };
  }, []);
  useEffect(() => {
    if (!data) return;
    const start = performance.now();
    const timer = setInterval(
      () => tick(data.now + (performance.now() - start) / 1000),
      1000,
    );
    return () => clearInterval(timer);
  }, [data]);
  const act = async (op: string, item?: Grant) => {
    try {
      const r = await api(op, item ? { task: item.task, ref: item.id } : {});
      if (op === "probe")
        modal.info({
          title: "读取权限实测",
          icon: null,
          okText: "关闭",
          content: (
            <div className="probe">
              <p>
                {item?.source}　·　{item?.task.slice(0, 8)}
              </p>
              {Object.entries(r).map(([k, v]) => (
                <div key={k} className="line">
                  <span>{k}</span>
                  <strong className={v ? "ok" : "bad"}>
                    {v ? <Check size={15} /> : <X size={15} />}
                    {v ? "允许" : "拒绝"}
                  </strong>
                </div>
              ))}
            </div>
          ),
        });
      if (op === "integrity")
        modal.info({
          title: "独立测试库校验",
          okText: "关闭",
          content:
            "改写前" +
            (r.before ? "通过" : "失败") +
            "，改写后" +
            (r.after ? "通过" : "失败") +
            "。演示未改动工作台数据。",
        });
      if (op === "revoke") message.success("已撤销，此条密文已失效");
      await load();
    } catch (e: any) {
      message.error(e.message);
    }
  };
  if (!data)
    return problem ? (
      <Alert
        showIcon
        type="warning"
        message={problem}
        action={
          <Button onClick={load} loading={loading}>
            重新连接
          </Button>
        }
      />
    ) : (
      <div className="loading">
        <Spin /> 正在核对授权状态…
      </div>
    );
  const clean = term.trim().toLowerCase();
  const group = data.items.filter((x) =>
    [x.task, x.source, x.purpose, x.receiver].some((v) =>
      v.toLowerCase().includes(clean),
    ),
  );
  const items = group.filter((x) => kind === "all" || kind === state(x, time));
  const events = data.log.filter((e) => action === "all" || action === e.op);
  const belongs = currentTask && data.items.some((x) => x.task === currentTask);
  return (
    <>
      {problem && (
        <Alert
          showIcon
          className="run-error"
          type="warning"
          message={problem + " 下方为上次取得的记录。"}
        />
      )}
      <section className="vault">
        <div className="sectionHead">
          <h2>
            <Database size={18} />
            共享记忆
          </h2>
          <div className="refresh-area">
            <small>更新于 {clock(new Date(data.now * 1000))}</small>
            <Button
              onClick={load}
              icon={<RefreshCw size={15} />}
              loading={loading}
            >
              刷新
            </Button>
          </div>
        </div>
        <div className="audit-tools">
          <div className="switch" role="group" aria-label="筛选授权状态">
            {Object.entries(options).map(([key, name]) => (
              <button
                key={key}
                aria-pressed={kind === key}
                onClick={() => choose(key)}
                className={kind === key ? "sel" : ""}
              >
                {name}
                <small>
                  {key === "all"
                    ? group.length
                    : group.filter((x) => state(x, time) === key).length}
                </small>
              </button>
            ))}
          </div>
          <div className="lookup">
            {belongs && (
              <button
                className="link"
                aria-pressed={clean === currentTask}
                onClick={() => {
                  search(clean === currentTask ? "" : currentTask!);
                  choose("all");
                }}
              >
                {clean === currentTask ? "取消限定" : "当前任务"}
              </button>
            )}
            <Input
              prefix={<Search size={15} />}
              allowClear
              value={term}
              onChange={(e) => search(e.target.value)}
              aria-label="搜索授权"
              placeholder="搜索任务、用途或接收者"
              maxLength={80}
            />
          </div>
        </div>
        {items.length ? (
          <div className="scroll">
            <table className="compact-rows">
              <thead>
                <tr>
                  {[
                    "任务",
                    "数据来源",
                    "授权用途",
                    "接收者",
                    "密文",
                    "状态",
                    "操作",
                  ].map((t) => (
                    <th key={t}>{t}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {items.map((x) => {
                  const label = state(x, time);
                  return (
                    <tr key={x.id}>
                      <td>
                        <code>{x.task.slice(0, 8)}</code>
                      </td>
                      <td data-field="数据来源">{x.source}</td>
                      <td data-field="授权用途">{x.purpose}</td>
                      <td data-field="接收者">{x.receiver}</td>
                      <td data-field="密文">{x.size} B</td>
                      <td data-field="状态">
                        <span className={"grant " + label}>
                          {label === "valid"
                            ? "有效至 " + clock(new Date(x.expires * 1000))
                            : options[label]}
                        </span>
                      </td>
                      <td className="actions">
                        <Button type="link" onClick={() => act("probe", x)}>
                          测试权限
                        </Button>
                        <Button
                          type="link"
                          danger
                          disabled={x.revoked}
                          onClick={() =>
                            modal.confirm({
                              title: "撤销该条共享记忆？",
                              content:
                                "将清除任务 " +
                                x.task.slice(0, 8) +
                                " 的" +
                                x.source +
                                "授权密文，保留审计事件。",
                              okText: "撤销",
                              cancelText: "取消",
                              okButtonProps: { danger: true },
                              onOk: () => act("revoke", x),
                            })
                          }
                        >
                          撤销
                        </Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-trace" role="status">
            {data.items.length ? (
              <>
                <p>未找到匹配的授权。</p>
                <button
                  className="link"
                  onClick={() => {
                    search("");
                    choose("all");
                  }}
                >
                  清除筛选
                </button>
              </>
            ) : (
              <p>执行一次本机差旅协作后可在这里测试权限。</p>
            )}
          </div>
        )}
        <p className="caption">
          <LockKeyhole size={14} /> 仅显示最近 40 份授权。密钥绑定本机 Windows
          用户。读取测试只返回权限判断，撤销仅影响后续访问。
        </p>
      </section>
      <section className="chain">
        <div className="sectionHead">
          <h2>
            {data.verified ? (
              <ShieldCheck size={19} />
            ) : (
              <ShieldAlert size={19} />
            )}
            审计链
            <span className={"proof " + (data.verified ? "ok" : "bad")}>
              {data.verified ? "校验通过" : "校验异常"}
            </span>
          </h2>
          <Button onClick={() => act("integrity")}>隔离库篡改演示</Button>
        </div>
        <div className="audit-tools">
          <p>当前列表最多显示最近 60 条事件</p>
          <select
            aria-label="筛选审计动作"
            value={action}
            onChange={(e) => filter(e.target.value)}
          >
            <option value="all">全部动作</option>
            {Object.entries(ops).map(([op, label]) => (
              <option value={op} key={op}>
                {label}
              </option>
            ))}
          </select>
        </div>
        {events.length ? (
          <div className="scroll">
            <table>
              <thead>
                <tr>
                  {[
                    "序号",
                    "时间",
                    "动作",
                    "主体",
                    "范围或处理",
                    "HMAC 前缀",
                  ].map((n) => (
                    <th key={n}>{n}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {events.map((e) => (
                  <tr key={e.seq}>
                    <td>{e.seq}</td>
                    <td>{clock(new Date(e.timestamp))}</td>
                    <td
                      className={
                        e.op === "deny" || e.op === "revoke" ? "caution" : ""
                      }
                    >
                      {ops[e.op] || e.op}
                    </td>
                    <td>{e.actor}</td>
                    <td>{e.action || e.scope || e.ref?.slice(0, 8) || "—"}</td>
                    <td>
                      <code>{e.digest}</code>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p>暂无匹配的审计事件。</p>
        )}
      </section>
    </>
  );
}
