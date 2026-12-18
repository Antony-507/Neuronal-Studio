import type { NeuralForgeApi } from '../../preload/index'

declare global {
  interface Window {
    nf: NeuralForgeApi
  }
}
