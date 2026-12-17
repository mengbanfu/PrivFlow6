import { useEffect, useState } from "react";
import { App, Button, Drawer, Popover, Tooltip } from "antd";
import {
  ArrowUpRight,
  BookOpenText,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  ChartNoAxesCombined,
  Database,
  Files,
  LayoutDashboard,
  ScanSearch,
  Activity,
  LockKeyhole,
  Maximize,
  Minimize,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Server,
  ShieldCheck,
  Landmark,
  Cpu,
  Waypoints,
  ShieldEllipsis,
  Columns2,
  ChartSpline,
  Scale,
  FolderCheck,
} from "lucide-react";
import { modelNames } from "./Team";
import brand from "./mark.svg";

const links = [
  ["角色工作台", Waypoints, "切换策略，点开任意角色查看分工和模型记录。"],
  ["差旅协作", Files, "载入合成样例，设置归档授权和策略后运行。"],
  ["通信监控", Activity, "逐条核对送达字段、越权项和本批模型调用。"],
  ["推断分析", ScanSearch, "从审批方视角复现两条线索如何缩小地点范围。"],
  ["记忆与审计", Database, "检查密文授权，测试不同用途，撤销后再次验证。"],
  [
    "历史实验",
    ChartNoAxesCombined,
    "回查 432 笔申请和三种配置，也可查看原版实验。",
  ],
  [
    "系统总览",
    LayoutDashboard,
    "查看当前业务配置、建议模型状态与差旅核验实例。",
  ],
  [
    "双层保护",
    ShieldEllipsis,
    "先看建议再看授权。在已登记的合成申请上运行同单对照。",
  ],
  ["微调前后", Columns2, "逐项核对同一条问题的 Base、DPO 输出和真实标签。"],
  ["训练中心", ChartSpline, "查看训练日志、优化步、验证点和适配器检查结果。"],
  ["实验对照", Scale, "比较 E0 至 E5、跨渠道消融、差旅与外部适配实验。"],
  ["数据与复现", FolderCheck, "核对冻结版本、配置、原始记录和结果来源。"],
] as const;
const menuOrder = [6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5];
const paths = [
  "workflow",
  "claims",
  "messages",
  "inference",
  "audit",
  "history",
  "overview",
  "protection",
  "alignment",
  "training",
  "experiments",
  "reproduce",
];
const groups: Record<number, string> = {
  6: "双层隐私保护",
  9: "训练与评测",
  0: "协作与回归",
};
const pageFromURL = () => {
  const index = paths.indexOf(location.hash.slice(1));
  return index < 0 ? 6 : index;
};

// Only the view name belongs in the URL. Neither drafts nor identifiers persist.
export function usePage() {
  const [page, change] = useState(pageFromURL);
  const go = (i: number) => {
    if (i !== pageFromURL()) history.pushState(null, "", "#" + paths[i]);
    change(i);
    window.scrollTo(0, 0);
  };
  useEffect(() => {
    const sync = () => {
      change(pageFromURL());
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", sync);
    window.addEventListener("popstate", sync);
    return () => {
      window.removeEventListener("hashchange", sync);
      window.removeEventListener("popstate", sync);
    };
  }, []);
  useEffect(() => {
    document.title = links[page][0] + " · PrivFlow 6";
  }, [page]);
  return [page, go] as const;
}
type Props = {
  page: number;
  go: (p: number) => void;
  narrow: boolean;
  toggle: () => void;
};
export function Sidebar({
  page,
  go,
  narrow,
  toggle,
  offline,
}: Props & { offline: boolean }) {
  const menu = (
    <nav aria-label="主导航">
      {menuOrder.map((i) => {
        const [name, Icon] = links[i];
        return (
          <div key={name}>
            {groups[i] && (
              <div className="group">
                <span>{groups[i]}</span>
              </div>
            )}
            <button
              aria-label={name}
              aria-current={page === i ? "page" : undefined}
              className={page === i ? "selected" : ""}
              title={name}
              onClick={() => {
                go(i);
              }}
            >
              <Icon size={18} />
              <span>{name}</span>
            </button>
          </div>
        );
      })}
    </nav>
  );
  return (
    <aside>
      <button
        className="brand"
        aria-label="PrivFlow 6 首页"
        onClick={() => {
          go(6);
        }}
      >
        <img alt="" src={brand} width="35" height="38" />
        <b>
          PrivFlow<sup>6</sup>
        </b>
      </button>
      {menu}
      <div className="side-bottom">
        <div className="security-note">
          <LockKeyhole size={18} />
          <div>
            <b>{offline ? "本地文件" : "本机运行"}</b>
            <small>合成数据 · 仅供演示</small>
          </div>
        </div>
        <button
          className="collapse"
          onClick={toggle}
          title={narrow ? "展开导航" : "收起导航"}
          aria-label={narrow ? "展开导航" : "收起导航"}
        >
          {narrow ? <PanelLeftOpen size={17} /> : <PanelLeftClose size={17} />}
          <span>收起导航</span>
        </button>
      </div>
    </aside>
  );
}

type HeaderProps = Pick<Props, "go" | "page"> & {
  models: Record<string, boolean> | null;
  privacy: any;
  refresh: () => Promise<void>;
  busy: boolean;
  offline: boolean;
};
export function Topbar({
  page,
  go,
  models,
  privacy,
  refresh,
  busy,
  offline,
}: HeaderProps) {
  const [guide, help] = useState(false);
  const [full, setFull] = useState(!!document.fullscreenElement);
  const [checking, setChecking] = useState(false);
  const { message } = App.useApp();
  useEffect(() => {
    const changed = () => setFull(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", changed);
    return () => document.removeEventListener("fullscreenchange", changed);
  }, []);
  const toggle = async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await document.documentElement.requestFullscreen();
    } catch {
      message.info("浏览器未允许全屏，可使用 F11。");
    }
  };
  const ready =
    Object.keys(modelNames).filter((key) => models?.[key]).length +
    Number(!!privacy?.loaded);
  const check = async () => {
    setChecking(true);
    try {
      await refresh();
    } finally {
      setChecking(false);
    }
  };
  const checked = models !== null && Object.keys(models).length > 0;
  const services = (
    <div className="services">
      <div className="sectionHead">
        <b>本机模型服务</b>
        <Button
          type="text"
          size="small"
          icon={<RefreshCw size={14} />}
          onClick={check}
          loading={checking}
        >
          刷新状态
        </Button>
      </div>
      {Object.entries(modelNames).map(([key, name]) => (
        <div className="service" key={key}>
          <Cpu size={16} />
          <b>{name}</b>
          <span className={models?.[key] ? "ok" : "caution"}>
            {!checked ? "未知" : models?.[key] ? "在线" : "未连接"}
          </span>
        </div>
      ))}
      <div className="service">
        <Cpu size={16} />
        <b>Qwen3 1.7B + DPO</b>
        <span className={privacy?.loaded ? "ok" : "caution"}>
          {privacy?.loaded ? "已核验" : "未加载"}
        </span>
      </div>
      <p>
        {!checked
          ? "未取得服务状态，请检查工作台启动窗口。"
          : ready === 4
            ? "三个业务模型与一个建议模型均可用。每 10 秒检查一次。"
            : "实测回放和实验数据仍可查看。启动本机模型后可发起新任务。"}
      </p>
    </div>
  );
  return (
    <header>
      <div className="trail">
        <Landmark size={17} />
        <span>高校差旅报销</span>
        <ChevronRight size={14} />
        <b>{links[page][0]}</b>
      </div>
      <div className="service-tools">
        {busy && (
          <button className="processing" onClick={() => go(0)}>
            <Activity size={15} />
            推理中
          </button>
        )}
        {offline ? (
          <span className="offline">
            <BookOpenText size={15} />
            离线阅览
          </span>
        ) : (
          <Popover
            trigger="click"
            placement="bottomRight"
            content={services}
            arrow={false}
          >
            <button className="service-state" aria-label="查看本机模型服务">
              <i className={checked && ready === 4 ? "light-on" : ""} />
              <span>模型服务</span>
              <b>
                {checked ? ready + " / 4" : models === null ? "检测中" : "未知"}
              </b>
              <ChevronDown size={14} />
            </button>
          </Popover>
        )}
        <span className="divider" />
        <Tooltip title="使用指引">
          <button
            className="icon-button"
            aria-label="使用指引"
            onClick={() => help(true)}
          >
            <CircleHelp size={19} />
          </button>
        </Tooltip>
        {document.fullscreenEnabled && (
          <Tooltip title={full ? "退出全屏" : "全屏展示"}>
            <button
              className="icon-button"
              aria-label={full ? "退出全屏" : "全屏展示"}
              onClick={toggle}
            >
              {full ? <Minimize size={18} /> : <Maximize size={18} />}
            </button>
          </Tooltip>
        )}
      </div>
      <Drawer
        title="使用指引"
        placement="right"
        width={440}
        open={guide}
        onClose={() => help(false)}
        destroyOnHidden
      >
        <div className="help">
          <h2>
            <ShieldCheck size={22} />
            差旅报销隐私协作
          </h2>
          <p>
            从「双层保护」进入一笔差旅，检查字段提议和最终动作。再打开「微调前后」核对模型自己的判断，最后回到实验对照看整体结果。
          </p>
          <div className="explain">
            <Server size={18} />
            <span>
              {offline
                ? "历史角色工作台有 11 个实测案例。点击「切换回放」可按策略或配置对照。运行「python src/launch.py」后可提交新任务和检查本机授权。"
                : "实测回放来自保存的本机运行。本次实测由当前任务产生。新申请只使用合成数据，不会发起财务操作。"}
            </span>
          </div>
          {links.map(([name, Icon, desc], i) => (
            <button
              className="guide-link"
              key={name}
              onClick={() => {
                go(i);
                help(false);
              }}
            >
              <Icon size={18} />
              <div>
                <b>{name}</b>
                <p>{desc}</p>
              </div>
              <ArrowUpRight size={15} />
            </button>
          ))}
        </div>
      </Drawer>
    </header>
  );
}
