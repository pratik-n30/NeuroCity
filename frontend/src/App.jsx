import React, { useEffect, useState, useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Plane, Box } from '@react-three/drei';

// The Car Component
const Car = ({ data }) => {
  const meshRef = useRef();

  // Smoothly animate to the new position (Interpolation)
  useFrame(() => {
    if (meshRef.current && data) {
      // Linear Interpolation (Lerp) for smoothness
      // Instead of teleporting, we move 10% of the way there every frame
      meshRef.current.position.x += (data.x - meshRef.current.position.x) * 0.1;
      meshRef.current.position.y += (data.y - meshRef.current.position.y) * 0.1;
      
      // Simple rotation (convert Heading to rotation around Z axis)
      meshRef.current.rotation.z = data.heading;
    }
  });

  return (
    <Box ref={meshRef} args={[2, 1, 1]} position={[0, 0, 0.5]}>
      <meshStandardMaterial color={data?.crashed ? "red" : "blue"} />
    </Box>
  );
};

// The Goal Component
const Goal = () => (
  <mesh position={[90, 90, 0.1]}>
    <ringGeometry args={[2, 4, 32]} />
    <meshBasicMaterial color="green" />
  </mesh>
);

export default function App() {
  const [carData, setCarData] = useState({ x: 50, y: 50, heading: 0 });
  const [status, setStatus] = useState("Connecting...");

  useEffect(() => {
    // Connect to Python Backend
    const ws = new WebSocket("ws://127.0.0.1:8000/ws");

    ws.onopen = () => setStatus("Connected ✅");
    ws.onclose = () => setStatus("Disconnected ❌");

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);
      setCarData(data);
    };

    return () => ws.close();
  }, []);

  return (
    <div style={{ width: "100vw", height: "100vh", background: "#111" }}>
      {/* UI Overlay */}
      <div style={{ position: "absolute", top: 20, left: 20, color: "white", zIndex: 10 }}>
        <h1>NeuroCity v1.0</h1>
        <p>Status: {status}</p>
        <p>Pos: {carData.x.toFixed(1)}, {carData.y.toFixed(1)}</p>
      </div>

      {/* 3D Scene */}
      <Canvas camera={{ position: [50, 50, 100], fov: 60 }}>
        <ambientLight intensity={0.5} />
        <pointLight position={[50, 50, 50]} />
        
        {/* The Floor (Grid) */}
        <gridHelper args={[200, 20]} rotation={[Math.PI / 2, 0, 0]} position={[50, 50, 0]} />
        
        {/* The Objects */}
        <Car data={carData} />
        <Goal />

        {/* Camera Controls */}
        <OrbitControls target={[50, 50, 0]} />
      </Canvas>
    </div>
  );
}