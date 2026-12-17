import {
  ReactFlow,
  Background,
  Handle,
  Position,
  MarkerType,
} from "@xyflow/react";
import { useLayoutEffect, useRef, useState } from "react";
import {
  TrainFront,
  Landmark,
  ClipboardCheck,
  Database,
  ShieldCheck,
  BookOpenCheck,
  Archive,
} from "lucide-react";
import "@xyflow/react/dist/style.css";

const titles = ["行程", "财务", "审批", "共享记忆", "隐私控制", "复核", "归档"];
const icons = [
  TrainFront,
  Landmark,
  ClipboardCheck,
  Database,
  ShieldCheck,
  BookOpenCheck,
  Archive,
];
const five = [0, 2, 3, -1, -1, 1, 4];
const three = [0, 1, 2, -1, -1];
type Params = {
  active?: string | false;
  models: string[];
  mode: string;
  pick: (i: number) => void;
};
type Data = {
  i: number;
  order: number;
  compact: boolean;
  active: boolean;
  sub: string;
  pick: Params["pick"];
};
function Station({ data }: { data: Data }) {
  const Icon = icons[data.i];
  const role = data.order >= 0;
  return (
    <>
      {[Position.Top, Position.Left, Position.Bottom, Position.Right].map(
        (p, i) => (
          <span key={p} className="ports">
            <Handle type="source" id={"s" + i} position={p} />
            <Handle type="target" id={"t" + i} position={p} />
          </span>
        ),
      )}
      <button
        className={[
          "station",
          "s" + data.i,
          data.active ? "busy" : "",
          data.compact ? "compact" : "",
        ].join(" ")}
        data-role={role ? titles[data.i] : undefined}
        aria-label={titles[data.i] + "的职责和权限"}
        aria-haspopup="dialog"
        title={"查看" + titles[data.i] + "的职责和权限"}
        onClick={() => data.pick(data.i)}
      >
        <span className="node-icon">
          <Icon size={data.compact ? 18 : 20} strokeWidth={1.85} />
        </span>
        <span className="node-text">
          <b>
            {titles[data.i]}
            {role && !data.compact ? "智能体" : ""}
          </b>
          <small>{data.sub}</small>
        </span>
      </button>
    </>
  );
}
const nodeTypes = { station: Station };
export default function Network({ active, models, mode, pick }: Params) {
  const canvas = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ w: 700, h: 300 });
  useLayoutEffect(() => {
    const target = canvas.current!;
    const resize = () => {
      const w = target.clientWidth,
        h = target.clientHeight;
      if (w && h)
        setBox((old) => (old.w === w && old.h === h ? old : { w, h }));
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(target);
    return () => observer.disconnect();
  }, []);
  const compact = box.w < 610,
    team = models.length === 5;
  // Keep the text at native CSS resolution even when the sidebar changes width.
  const padX = Math.round(
    Math.max(compact ? 5 : 12, Math.min(110, box.w * (compact ? 0.02 : 0.065))),
  );
  const padY = Math.round(Math.min(24, box.h * 0.062));
  const width = Math.min(
    compact ? 122 : 182,
    Math.floor((box.w - 2 * padX - (compact ? 34 : 90)) / 3),
  );
  const height = compact ? 76 : Math.min(70, Math.round(box.h * 0.24));
  const dx = Math.round((box.w - 2 * padX - width) / 2),
    dy = Math.round((box.h - 2 * padY - height) / 2);
  const roles = team ? five : three;
  const layout = team
    ? [
        [0, 0],
        [1, 0],
        [2, 0],
        [1, 2],
        [1, 1],
        [0, 2],
        [2, 2],
      ]
    : [
        [0, 1],
        [1, 0],
        [2, 1],
        [1, 2],
        [1, 1],
      ];
  const nodes = layout.map(([col, row], i) => ({
    id: String(i),
    type: "station",
    width,
    height,
    position: { x: col * dx + padX, y: row * dy + padY },
    data: {
      i,
      compact,
      order: roles[i],
      active: titles[i] === active,
      pick,
      sub:
        roles[i] >= 0
          ? models[roles[i]]
          : i === 3
            ? compact
              ? "AES-GCM"
              : "AES-GCM · 限时"
            : mode,
    },
  }));
  const connections = [
    [0, 4, 3, 1],
    [4, 1, 0, 2],
    [4, 2, 3, 1],
    [3, 4, 0, 2],
    ...(team
      ? [
          [5, 4, 3, 1],
          [6, 4, 1, 3],
        ]
      : []),
  ];
  const edges = connections.map(([a, b, h, t], i) => {
    const moving = active === titles[a] || active === titles[b];
    const color = i === 3 || moving ? "#078676" : "#8098ac";
    const marker = {
      type: MarkerType.ArrowClosed,
      width: 6.5,
      height: 6.5,
      color,
    };
    return {
      id: String(i),
      source: String(a),
      target: String(b),
      sourceHandle: "s" + h,
      targetHandle: "t" + t,
      type: i === 3 || i === 1 || !team ? "straight" : "smoothstep",
      pathOptions: { borderRadius: compact ? 6 : 13, offset: compact ? 3 : 8 },
      animated: moving,
      style: { stroke: color, strokeWidth: moving ? 2.3 : 1.7 },
      markerStart: i === 1 || i === 3 ? marker : undefined,
      markerEnd: marker,
    };
  });
  return (
    <div className="net" ref={canvas} aria-label="智能体与隐私控制器的协作关系">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        nodeTypes={nodeTypes}
        viewport={{ x: 0, y: 0, zoom: 1 }}
        zoomOnPinch={false}
        preventScrolling={false}
        nodesConnectable={false}
        nodesDraggable={false}
        nodesFocusable={false}
        edgesFocusable={false}
        zoomOnScroll={false}
        panOnDrag={false}
        zoomOnDoubleClick={false}
        elementsSelectable={false}
        disableKeyboardA11y
        autoPanOnNodeFocus={false}
      >
        <Background gap={18} color="#d6e2e6" size={1.05} />
      </ReactFlow>
    </div>
  );
}
