import React, { useRef, useMemo } from 'react'
import { Canvas, useFrame } from '@react-three/fiber'
import { Float, MeshDistortMaterial } from '@react-three/drei'
import * as THREE from 'three'

// Clean, non-neon color palettes shifted dynamically by state
const PALETTES = {
  idle: {
    coreColor: '#475569',
    emissiveColor: '#1e293b',
    ringColor: '#64748b',
    gridColor: '#1e293b',
    particleColor: '#94a3b8',
    lightColor: '#94a3b8',
    fogColor: '#0b0e14',
    coreSpeed: 0.75,
    ringSpeed: 0.55,
    distort: 0.28,
    lightIntensity: 2.0,
  },
  analyzing: {
    // Warm non-neon amber/yellow while analyzing
    coreColor: '#ca8a04',
    emissiveColor: '#854d0e',
    ringColor: '#d97706',
    gridColor: '#452707',
    particleColor: '#eab308',
    lightColor: '#eab308',
    fogColor: '#120e06',
    coreSpeed: 3.2,
    ringSpeed: 2.6,
    distort: 0.58,
    lightIntensity: 4.0,
  },
  real: {
    // Calm muted sage/forest green for REAL
    coreColor: '#2f6f4e',
    emissiveColor: '#1b4332',
    ringColor: '#4a8c67',
    gridColor: '#132a1e',
    particleColor: '#6ea887',
    lightColor: '#529972',
    fogColor: '#08110c',
    coreSpeed: 0.9,
    ringSpeed: 0.7,
    distort: 0.25,
    lightIntensity: 2.6,
  },
  fake: {
    // Clean non-neon deep crimson red for FAKE
    coreColor: '#b91c1c',
    emissiveColor: '#7f1d1d',
    ringColor: '#dc2626',
    gridColor: '#450a0a',
    particleColor: '#e57373',
    lightColor: '#dc2626',
    fogColor: '#140809',
    coreSpeed: 2.0,
    ringSpeed: 1.7,
    distort: 0.52,
    lightIntensity: 3.8,
  },
}

function resolveStateKey(isAnalyzing, verdict) {
  if (isAnalyzing) return 'analyzing'
  if (!verdict) return 'idle'
  const v = String(verdict).toUpperCase()
  if (v === 'FAKE' || v.includes('DEEPFAKE') || v.includes('SYNTHETIC')) return 'fake'
  if (v === 'REAL' || v.includes('AUTHENTIC')) return 'real'
  return 'idle'
}

// 3D Polyhedral Core + Concentric Rings with smooth Z-sweep during analysis
function CentralCore3D({ targetPalette, isAnalyzing }) {
  const groupRef = useRef()
  const coreRef = useRef()
  const ring1Ref = useRef()
  const ring2Ref = useRef()
  const ring3Ref = useRef()
  const cageRef = useRef()
  const coreMatRef = useRef()

  const currZ = useRef(-2.0)
  const currRotY = useRef(0)
  const currRotX = useRef(0)
  const unitScale = useMemo(() => new THREE.Vector3(1, 1, 1), [])

  const targetCore = useMemo(() => new THREE.Color(targetPalette.coreColor), [targetPalette.coreColor])
  const targetEmissive = useMemo(() => new THREE.Color(targetPalette.emissiveColor), [targetPalette.emissiveColor])

  useFrame((state, delta) => {
    const elapsed = state.clock.getElapsedTime()
    const coreSpd = targetPalette.coreSpeed
    const ringSpd = targetPalette.ringSpeed

    const mouseX = state.pointer.x * 0.35
    const mouseY = state.pointer.y * 0.25

    if (groupRef.current) {
      if (isAnalyzing) {
        // Continuous back-to-front and front-to-back depth travel along Z axis
        const sweepPhase = Math.sin(elapsed * 1.5)
        const targetZ = -2.35 + sweepPhase * 5.15
        currZ.current = THREE.MathUtils.lerp(currZ.current, targetZ, 0.08)
        groupRef.current.position.z = currZ.current

        currRotY.current += delta * 2.0
        groupRef.current.rotation.y = currRotY.current + mouseX

        const targetTiltX = Math.sin(elapsed * 1.2) * 0.26 - mouseY
        currRotX.current = THREE.MathUtils.lerp(currRotX.current, targetTiltX, 0.08)
        groupRef.current.rotation.x = currRotX.current

        const scaleFactor = 1.0 + Math.sin(elapsed * 2.8) * 0.04
        groupRef.current.scale.setScalar(scaleFactor)
      } else {
        currZ.current = THREE.MathUtils.lerp(currZ.current, -2.0, 0.05)
        groupRef.current.position.z = currZ.current

        currRotY.current += delta * 0.32 * coreSpd
        groupRef.current.rotation.y = currRotY.current + mouseX

        const targetTiltX = -mouseY
        currRotX.current = THREE.MathUtils.lerp(currRotX.current, targetTiltX, 0.05)
        groupRef.current.rotation.x = currRotX.current

        groupRef.current.scale.lerp(unitScale, 0.05)
      }
    }

    if (coreRef.current) {
      coreRef.current.rotation.y += delta * (isAnalyzing ? 1.8 : 0.45 * coreSpd)
      coreRef.current.rotation.z += delta * (isAnalyzing ? 0.9 : 0.22 * coreSpd)
    }
    if (cageRef.current) {
      cageRef.current.rotation.y -= delta * (isAnalyzing ? 1.3 : 0.28 * coreSpd)
      cageRef.current.rotation.x += delta * (isAnalyzing ? 0.9 : 0.18 * coreSpd)
    }
    if (ring1Ref.current) {
      ring1Ref.current.rotation.x += delta * (isAnalyzing ? 2.2 : 0.6 * ringSpd)
      ring1Ref.current.rotation.y += delta * (isAnalyzing ? 1.4 : 0.35 * ringSpd)
    }
    if (ring2Ref.current) {
      ring2Ref.current.rotation.y -= delta * (isAnalyzing ? 2.4 : 0.7 * ringSpd)
      ring2Ref.current.rotation.z += delta * (isAnalyzing ? 1.5 : 0.4 * ringSpd)
    }
    if (ring3Ref.current) {
      ring3Ref.current.rotation.z += delta * (isAnalyzing ? 2.6 : 0.5 * ringSpd)
      ring3Ref.current.position.y = Math.sin(elapsed * (isAnalyzing ? 4.2 : 2.2 * coreSpd)) * (isAnalyzing ? 1.0 : 0.6)
    }

    if (coreMatRef.current) {
      coreMatRef.current.color.lerp(targetCore, 0.08)
      coreMatRef.current.emissive.lerp(targetEmissive, 0.08)

      if (isAnalyzing) {
        coreMatRef.current.distort = 0.5 + Math.sin(elapsed * 6) * 0.2
      } else {
        coreMatRef.current.distort = THREE.MathUtils.lerp(
          coreMatRef.current.distort || 0.28,
          targetPalette.distort,
          0.05
        )
      }
    }
  })

  return (
    <group ref={groupRef} position={[0, 0, -2]}>
      <pointLight
        color={targetPalette.lightColor}
        intensity={targetPalette.lightIntensity}
        distance={24}
      />

      <mesh ref={coreRef} scale={1.45}>
        <sphereGeometry args={[1, 48, 48]} />
        <MeshDistortMaterial
          ref={coreMatRef}
          color={targetPalette.coreColor}
          emissive={targetPalette.emissiveColor}
          emissiveIntensity={0.65}
          roughness={0.35}
          metalness={0.65}
          distort={targetPalette.distort}
          speed={targetPalette.coreSpeed * 1.4}
        />
      </mesh>

      <mesh ref={cageRef} scale={2.05}>
        <icosahedronGeometry args={[1, 1]} />
        <meshStandardMaterial
          color={targetPalette.ringColor}
          emissive={targetPalette.coreColor}
          emissiveIntensity={0.35}
          wireframe
          transparent
          opacity={0.42}
        />
      </mesh>

      <mesh ref={ring1Ref} scale={2.75}>
        <torusGeometry args={[1, 0.018, 12, 96]} />
        <meshBasicMaterial
          color={targetPalette.ringColor}
          wireframe
          transparent
          opacity={0.55}
        />
      </mesh>

      <mesh ref={ring2Ref} scale={3.25}>
        <torusGeometry args={[1, 0.016, 12, 96]} />
        <meshBasicMaterial
          color={targetPalette.coreColor}
          wireframe
          transparent
          opacity={0.45}
        />
      </mesh>

      <mesh ref={ring3Ref} scale={3.65} rotation={[Math.PI / 2, 0, 0]}>
        <torusGeometry args={[1, 0.022, 12, 96]} />
        <meshBasicMaterial
          color={targetPalette.ringColor}
          transparent
          opacity={0.55}
        />
      </mesh>
    </group>
  )
}

function AmbientSpatialGeometry({ targetPalette, isAnalyzing }) {
  const pointsRef = useRef()
  const gridRef = useRef()

  const count = 320
  const positions = useMemo(() => {
    const pos = new Float32Array(count * 3)
    for (let i = 0; i < count; i++) {
      pos[i * 3] = (Math.random() - 0.5) * 58
      pos[i * 3 + 1] = (Math.random() - 0.5) * 42
      pos[i * 3 + 2] = (Math.random() - 0.5) * 42 - 6
    }
    return pos
  }, [count])

  useFrame((state, delta) => {
    const elapsed = state.clock.getElapsedTime()
    const partSpd = isAnalyzing ? 2.2 : targetPalette.coreSpeed

    if (pointsRef.current) {
      pointsRef.current.rotation.y += delta * 0.03 * partSpd
      pointsRef.current.rotation.x = Math.sin(elapsed * 0.1) * 0.04
    }
    if (gridRef.current) {
      const gridSpd = isAnalyzing ? 3.2 : targetPalette.coreSpeed * 1.4
      gridRef.current.position.z = ((elapsed * gridSpd) % 2) - 1
    }
  })

  return (
    <group>
      <points ref={pointsRef}>
        <bufferGeometry>
          <bufferAttribute
            attach="attributes-position"
            count={positions.length / 3}
            array={positions}
            itemSize={3}
          />
        </bufferGeometry>
        <pointsMaterial
          size={0.1}
          color={targetPalette.particleColor}
          transparent
          opacity={0.65}
          sizeAttenuation
        />
      </points>

      <group position={[0, -7, -10]} rotation={[-Math.PI / 2.3, 0, 0]}>
        <gridHelper
          ref={gridRef}
          args={[80, 40, targetPalette.ringColor, targetPalette.gridColor]}
        />
      </group>
    </group>
  )
}

export default function FullPageBackground3D({ isAnalyzing = false, verdict = null }) {
  const stateKey = resolveStateKey(isAnalyzing, verdict)
  const targetPalette = PALETTES[stateKey]

  return (
    <div
      className="fixed inset-0 w-full h-full pointer-events-none overflow-hidden select-none transition-colors duration-700"
      style={{ zIndex: 0, backgroundColor: targetPalette.fogColor }}
      aria-hidden="true"
    >
      <Canvas
        camera={{ position: [0, 0, 9], fov: 50 }}
        gl={{ antialias: true, alpha: true }}
        className="w-full h-full pointer-events-none"
      >
        <fog attach="fog" args={[targetPalette.fogColor, 6, 32]} />
        <ambientLight intensity={0.85} />
        <directionalLight position={[10, 10, 5]} intensity={1.2} color={targetPalette.coreColor} />
        <directionalLight position={[-10, -10, -5]} intensity={0.7} color={targetPalette.ringColor} />

        <Float speed={isAnalyzing ? 2.2 : 1.1} rotationIntensity={isAnalyzing ? 0.25 : 0.12} floatIntensity={isAnalyzing ? 0.18 : 0.35}>
          <CentralCore3D targetPalette={targetPalette} isAnalyzing={isAnalyzing} />
        </Float>

        <AmbientSpatialGeometry targetPalette={targetPalette} isAnalyzing={isAnalyzing} />
      </Canvas>

      <div
        className="absolute inset-0 pointer-events-none transition-all duration-700"
        style={{
          background: `radial-gradient(ellipse at 50% 35%, transparent 25%, ${targetPalette.fogColor} 92%)`,
        }}
      />
    </div>
  )
}
