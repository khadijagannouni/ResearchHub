import type { ComponentProps } from 'react'

import Workspace from './Workspace'
import ResearchAssistant from './ResearchAssistant'

export default function WorkspaceWithAssistant(
  props: ComponentProps<typeof Workspace>,
) {
  return (
    <>
      <Workspace {...props} />

      <ResearchAssistant
        key={props.user.id}
        onExpired={props.onExpired}
      />
    </>
  )
}
