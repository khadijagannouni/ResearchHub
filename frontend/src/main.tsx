import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import App from './App'
import './index.css'
import './refinement.css'
import './experience.css'
import './lighting.css'
import './workspace.css'
import './publication-access.css'
import './topics.css'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>
)
