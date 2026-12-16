import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export default function Sculpture({
  paused,
  stage,
  mode,
  reset,
  onStage,
}: {
  paused: boolean;
  stage: number;
  mode: string;
  reset: number;
  onStage: (n: number) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const state = useRef({ paused, stage, mode });
  const cameraReset = useRef<(() => void) | null>(null);
  const pick = useRef(onStage);
  pick.current = onStage;
  state.current = { paused, stage, mode };
  const [fallback, setFallback] = useState(false);
  useEffect(() => {
    cameraReset.current?.();
  }, [reset]);
  useEffect(() => {
    const el = host.current!;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setFallback(true);
      return;
    }
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.65));
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 100);
    camera.position.set(9, 7, 12);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.enablePan = false;
    controls.minDistance = 7;
    controls.maxDistance = 24;
    controls.target.set(0, 0.15, 0);
    cameraReset.current = () => {
      camera.position.set(9, 7, 12);
      controls.target.set(0, 0.15, 0);
    };
    scene.add(new THREE.AmbientLight(0xffffff, 2));
    const light = new THREE.DirectionalLight(0xffffff, 4);
    light.position.set(3, 8, 5);
    scene.add(light);
    const group = new THREE.Group();
    group.rotation.y = -0.15;
    scene.add(group);
    const selectable: THREE.Object3D[] = [];
    const materials: THREE.MeshPhysicalMaterial[] = [];
    for (let layer = 0; layer < 7; layer++) {
      const x = (layer - 3) * 1.05;
      const material = new THREE.MeshPhysicalMaterial({
        color: layer === 6 ? 0xa6edce : 0x7357e8,
        transparent: true,
        opacity: 0.13,
        roughness: 0.3,
        metalness: 0.08,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      materials.push(material);
      const pane = new THREE.Mesh(
        new THREE.BoxGeometry(0.1, 3.3, 3.3),
        material,
      );
      pane.position.x = x;
      pane.userData.stage = layer;
      group.add(pane);
      selectable.push(pane);
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(pane.geometry),
        new THREE.LineBasicMaterial({
          color: 0x7357e8,
          transparent: true,
          opacity: 0.25,
        }),
      );
      edges.position.copy(pane.position);
      group.add(edges);
      const nodes = new THREE.InstancedMesh(
        new THREE.SphereGeometry(0.045, 8, 6),
        new THREE.MeshStandardMaterial({
          color: layer === 6 ? 0x77bfa2 : 0x7357e8,
          roughness: 0.4,
        }),
        49,
      );
      const dummy = new THREE.Object3D();
      for (let j = 0; j < 49; j++) {
        dummy.position.set(
          x,
          ((j % 7) - 3) * 0.43,
          (Math.floor(j / 7) - 3) * 0.43,
        );
        dummy.updateMatrix();
        nodes.setMatrixAt(j, dummy.matrix);
      }
      group.add(nodes);
    }
    const positions: number[] = [];
    for (let l = 0; l < 6; l++)
      for (let j = 0; j < 24; j++) {
        const a = (j * 13 + 7) % 49;
        const b = (j * 17 + l * 3) % 49;
        positions.push(
          (l - 3) * 1.05,
          ((a % 7) - 3) * 0.43,
          (Math.floor(a / 7) - 3) * 0.43,
          (l - 2) * 1.05,
          ((b % 7) - 3) * 0.43,
          (Math.floor(b / 7) - 3) * 0.43,
        );
      }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(positions, 3),
    );
    const paths = new THREE.LineSegments(
      geometry,
      new THREE.LineBasicMaterial({
        color: 0x7357e8,
        transparent: true,
        opacity: 0.16,
      }),
    );
    group.add(paths);
    const pulses = new THREE.InstancedMesh(
      new THREE.SphereGeometry(0.035, 6, 5),
      new THREE.MeshBasicMaterial({ color: 0x7357e8 }),
      36,
    );
    group.add(pulses);
    const dummy = new THREE.Object3D();
    // Distinct input blocks and output columns separate the visual endpoints.
    const inputMaterial = new THREE.MeshStandardMaterial({
      color: 0x4265f5,
      transparent: true,
      opacity: 0.5,
      roughness: 0.5,
    });
    for (let i = 0; i < 6; i++) {
      const token = new THREE.Mesh(
        new THREE.BoxGeometry(0.28, 0.3, 0.3),
        inputMaterial,
      );
      token.position.set(-4.25, (i - 2.5) * 0.46, 0.15);
      group.add(token);
    }
    for (let i = 0; i < 6; i++) {
      const height = [1.65, 1.2, 0.85, 0.65, 0.45, 0.25][i];
      const bar = new THREE.Mesh(
        new THREE.BoxGeometry(0.15, height, 0.15),
        new THREE.MeshStandardMaterial({ color: 0x8bc6ac, roughness: 0.6 }),
      );
      bar.position.set(4.15, height / 2 - 1.3, (i - 2.5) * 0.4);
      group.add(bar);
    }
    const grid = new THREE.GridHelper(15, 30, 0xd9dcd7, 0xe8eae5);
    grid.position.y = -2.5;
    scene.add(grid);
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(4.5, 4.51, 100),
      new THREE.MeshBasicMaterial({ color: 0xd7dbd5, side: THREE.DoubleSide }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = -2.48;
    scene.add(ring);
    const resize = new ResizeObserver(() => {
      const { width, height } = el.getBoundingClientRect();
      renderer.setSize(width, height);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
    });
    resize.observe(el);
    let visible = true;
    const observer = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
    });
    observer.observe(el);
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    let frame = 0;
    let t = 0;
    let last = 0;
    function animate(now: number) {
      frame = requestAnimationFrame(animate);
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      if (!visible || document.hidden) return;
      if (!state.current.paused && !reduced.matches) t += dt;
      materials.forEach((m, i) => {
        m.opacity = i === Math.min(state.current.stage, 6) ? 0.32 : 0.09;
        m.wireframe = state.current.mode === "Structure";
      });
      paths.visible = state.current.mode !== "Layers";
      pulses.visible = paths.visible;
      for (let i = 0; i < 36; i++) {
        const f = (t * 0.24 + i / 36) % 1;
        const idx = ((i * 7) % 144) * 6;
        dummy.position.set(
          THREE.MathUtils.lerp(positions[idx], positions[idx + 3], f),
          THREE.MathUtils.lerp(positions[idx + 1], positions[idx + 4], f),
          THREE.MathUtils.lerp(positions[idx + 2], positions[idx + 5], f),
        );
        dummy.updateMatrix();
        pulses.setMatrixAt(i, dummy.matrix);
      }
      pulses.instanceMatrix.needsUpdate = true;
      controls.update();
      renderer.render(scene, camera);
    }
    frame = requestAnimationFrame(animate);
    let down = { x: 0, y: 0 };
    const pointerDown = (e: PointerEvent) => {
      down = { x: e.clientX, y: e.clientY };
    };
    const click = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5) return;
      const r = el.getBoundingClientRect();
      const ray = new THREE.Raycaster();
      ray.setFromCamera(
        new THREE.Vector2(
          ((e.clientX - r.left) / r.width) * 2 - 1,
          (-(e.clientY - r.top) / r.height) * 2 + 1,
        ),
        camera,
      );
      const hit = ray.intersectObjects(selectable)[0];
      if (hit) pick.current(hit.object.userData.stage);
    };
    const lost = (e: Event) => {
      e.preventDefault();
      setFallback(true);
    };
    renderer.domElement.addEventListener("webglcontextlost", lost);
    renderer.domElement.addEventListener("pointerdown", pointerDown);
    renderer.domElement.addEventListener("pointerup", click);
    return () => {
      cancelAnimationFrame(frame);
      resize.disconnect();
      observer.disconnect();
      controls.dispose();
      scene.traverse((o) => {
        if (
          o instanceof THREE.Mesh ||
          o instanceof THREE.LineSegments ||
          o instanceof THREE.GridHelper
        ) {
          o.geometry.dispose();
          const ms = Array.isArray(o.material) ? o.material : [o.material];
          ms.forEach((m) => m.dispose());
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
      cameraReset.current = null;
    };
  }, []);
  return (
    <div
      className="sculpture"
      ref={host}
      role="img"
      aria-label="Interactive abstract transformer: seven connected numerical processing layers. Drag to rotate and scroll to zoom."
    >
      {fallback && (
        <div className="fallback">
          <svg viewBox="0 0 600 400">
            {Array.from({ length: 7 }, (_, i) => (
              <g
                key={i}
                transform={`translate(${80 + i * 60},${180 - i * 12}) skewY(-24)`}
              >
                <rect
                  width="95"
                  height="160"
                  fill="#7357e8"
                  fillOpacity=".09"
                  stroke="#7357e8"
                />
                {Array.from({ length: 20 }, (_, j) => (
                  <circle
                    key={j}
                    cx={12 + (j % 4) * 23}
                    cy={12 + Math.floor(j / 4) * 33}
                    r="2"
                    fill="#7357e8"
                  />
                ))}
              </g>
            ))}
          </svg>
          <p>Static architecture · WebGL unavailable</p>
        </div>
      )}
    </div>
  );
}
