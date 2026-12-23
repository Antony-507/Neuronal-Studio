import type { NeuronalStudioApi } from '../../preload/index'

declare global {
  interface Window {
    nf: NeuronalStudioApi
  }
}
