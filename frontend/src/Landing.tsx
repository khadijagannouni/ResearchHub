import {
  useCallback,
  useEffect,
  useId,
  useState,
} from 'react'


/* =========================================
   SCIENTIFIC FIELD VISUALIZATION
   ========================================= */

function surfacePoint(u: number, v: number) {
  const wave = Math.sin(u * Math.PI * 2 + 0.65)

  const twist = Math.cos(u * Math.PI * 1.35 - 0.6)

  const width = 145 + 65 * Math.cos(u * Math.PI * 2)

  return {
    x:
      70 +
      u * 870 +
      v * 105 * Math.sin(u * Math.PI),

    y:
      520 -
      u * 205 +
      165 * wave +
      v * width * twist +
      28 * v * v,
  }
}


function makeLongitudinalPath(v: number) {
  return Array.from({ length: 121 }, (_, i) => {
    const point = surfacePoint(i / 120, v)

    return `${i === 0 ? 'M' : 'L'}${point.x.toFixed(2)},${point.y.toFixed(2)}`
  }).join(' ')
}


function makeTransversePath(u: number) {
  return Array.from({ length: 51 }, (_, i) => {
    const point = surfacePoint(u, -1 + (i / 50) * 2)

    return `${i === 0 ? 'M' : 'L'}${point.x.toFixed(2)},${point.y.toFixed(2)}`
  }).join(' ')
}


const longitudinal = Array.from(
  { length: 55 },
  (_, i) => makeLongitudinalPath(-1 + (i / 54) * 2)
)

const transverse = Array.from(
  { length: 43 },
  (_, i) => makeTransversePath(i / 42)
)

const surfaceOutline =
  makeLongitudinalPath(-1) +
  ' ' +
  Array.from({ length: 121 }, (_, i) => {
    const point = surfacePoint(1 - i / 120, 1)
    return `L${point.x.toFixed(2)},${point.y.toFixed(2)}`
  }).join(' ') +
  ' Z'


export function FieldArt() {
  const uid = useId()

  const lineId = `${uid}-line`
  const fillId = `${uid}-fill`
  const glowId = `${uid}-glow`

  const markers = [
    [0.17, -0.55],
    [0.31, 0.3],
    [0.44, -0.1],
    [0.57, 0.5],
    [0.71, -0.65],
    [0.83, 0.15],
    [0.94, -0.4],
  ]

  return (
    <svg
      className="field-art"
      viewBox="0 0 1000 850"
      fill="none"
      aria-hidden="true"
      focusable="false"
    >
      <defs>
        <linearGradient
          id={lineId}
          x1="0"
          y1="650"
          x2="1000"
          y2="150"
          gradientUnits="userSpaceOnUse"
        >
          <stop
            offset="0%"
            stopColor="#477d64"
            stopOpacity="0.08"
          />

          <stop
            offset="30%"
            stopColor="#83b695"
            stopOpacity="0.5"
          />

          <stop
            offset="65%"
            stopColor="#c4e3a6"
            stopOpacity="0.95"
          />

          <stop
            offset="100%"
            stopColor="#8bb5a0"
            stopOpacity="0.15"
          />
        </linearGradient>

        <linearGradient
          id={fillId}
          x1="100"
          y1="700"
          x2="850"
          y2="100"
          gradientUnits="userSpaceOnUse"
        >
          <stop
            offset="0%"
            stopColor="#1a5142"
            stopOpacity="0.05"
          />

          <stop
            offset="55%"
            stopColor="#548d6b"
            stopOpacity="0.24"
          />

          <stop
            offset="100%"
            stopColor="#d2e8ac"
            stopOpacity="0.06"
          />
        </linearGradient>

        <radialGradient id={glowId}>
          <stop
            offset="0%"
            stopColor="#c6e3a1"
            stopOpacity=".20"
          />

          <stop
            offset="100%"
            stopColor="#c6e3a1"
            stopOpacity="0"
          />
        </radialGradient>
      </defs>

      <ellipse
        cx="620"
        cy="340"
        rx="355"
        ry="280"
        fill={`url(#${glowId})`}
      />

      <g className="field-surface">
        <path
          d={surfaceOutline}
          fill={`url(#${fillId})`}
        />

        {longitudinal.map((path, index) => (
          <path
            key={`long-${index}`}
            d={path}
            stroke={`url(#${lineId})`}
            strokeWidth={index % 9 === 0 ? 1.2 : 0.65}
            opacity={index % 9 === 0 ? 0.95 : 0.65}
          />
        ))}

        {transverse.map((path, index) => (
          <path
            key={`cross-${index}`}
            d={path}
            stroke={`url(#${lineId})`}
            strokeWidth="0.65"
            opacity="0.45"
          />
        ))}

        {markers.map(([u, v], index) => {
          const point = surfacePoint(u, v)

          return (
            <g key={index}>
              <circle
                cx={point.x}
                cy={point.y}
                r="8"
                stroke="#d4e9bb"
                strokeOpacity=".20"
                strokeWidth=".8"
              />

              <circle
                cx={point.x}
                cy={point.y}
                r="2.5"
                fill="#d9edc4"
                opacity=".9"
              />
            </g>
          )
        })}
      </g>
    </svg>
  )
}


/* =========================================
   LIGHTWEIGHT FRONTEND NAVIGATION
   ========================================= */

export function useResearchRoute() {
  const [path, setPath] = useState(
    () => window.location.pathname
  )

  useEffect(() => {
    const sync = () => {
      setPath(window.location.pathname)
    }

    window.addEventListener('popstate', sync)

    return () => {
      window.removeEventListener('popstate', sync)
    }
  }, [])

  const navigate = useCallback(
    (next: string, replace = false) => {
      if (window.location.pathname !== next) {
        if (replace) {
          window.history.replaceState(null, '', next)
        } else {
          window.history.pushState(null, '', next)
        }
      }

      setPath(next)

      window.scrollTo({
        top: 0,
        behavior: 'instant',
      })
    },
    []
  )

  return { path, navigate }
}


/* =========================================
   PUBLIC LANDING PAGE
   ========================================= */

export default function LandingPage({
  onEnter,
}: {
  onEnter: () => void
}) {
  const [leaving, setLeaving] = useState(false)

  useEffect(() => {
    document.title = 'ResearchHub — Scientific discovery'
  }, [])

  useEffect(() => {
    if (!leaving) return

    const reducedMotion = window.matchMedia(
      '(prefers-reduced-motion: reduce)'
    ).matches

    const timer = window.setTimeout(
      onEnter,
      reducedMotion ? 0 : 420
    )

    return () => window.clearTimeout(timer)
  }, [leaving, onEnter])

  return (
    <main
      className={`landing-page ${leaving ? 'is-leaving' : ''}`}
    >
      <div
        className="landing-atmosphere"
        aria-hidden="true"
      />

      <div
        className="landing-grid"
        aria-hidden="true"
      />

      <div
        className="landing-art"
        aria-hidden="true"
      >
        <FieldArt />
      </div>

      <div
        className="landing-vignette"
        aria-hidden="true"
      />

      <div className="landing-content">
        <div className="landing-hero">

          <div className="landing-name-reveal">
            <h1>ResearchHub<span>.</span></h1>
          </div>

          <div className="landing-introduction">
            <p>
              Explore scientific literature through
              personalized recommendations.
            </p>

            <p>
              Discover relevant publications, connect ideas
              across research fields, and understand the
              evidence behind every recommendation.
            </p>
          </div>

          <button
            className="landing-enter"
            disabled={leaving}
            onClick={() => setLeaving(true)}
          >
            <span>Enter ResearchHub</span>

            <svg
              viewBox="0 0 24 24"
              fill="none"
              aria-hidden="true"
            >
              <path
                d="M4 12h15M13 6l6 6-6 6"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </button>
        </div>
      </div>
    </main>
  )
}
