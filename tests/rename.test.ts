import { describe, expect, it } from 'vitest'
import { execFileSync } from 'child_process'
import fs from 'fs'
import os from 'os'
import path from 'path'
import { carryOverUserData } from '../src/main/services/userData'

const tmp = (): string => fs.mkdtempSync(path.join(os.tmpdir(), 'nf-rename-'))

describe('cambio de nombre a Neuronal Studio', () => {
  it('trae los datos de la carpeta anterior sin tocarla', () => {
    const root = tmp()
    const [from, to] = [path.join(root, 'NeuralForge Studio'), path.join(root, 'Neuronal Studio')]
    fs.mkdirSync(path.join(from, 'inspections'), { recursive: true })
    fs.writeFileSync(path.join(from, 'library.json'), '["gem2"]')
    fs.writeFileSync(path.join(from, 'inspections', 'a.json'), '{}')
    fs.mkdirSync(path.join(from, 'Cache'))
    carryOverUserData(from, to)
    expect(fs.readFileSync(path.join(to, 'library.json'), 'utf8')).toBe('["gem2"]')
    expect(fs.existsSync(path.join(to, 'inspections', 'a.json'))).toBe(true)
    expect(fs.existsSync(path.join(to, 'Cache'))).toBe(false)
    expect(fs.existsSync(path.join(from, 'library.json'))).toBe(true)
    fs.rmSync(root, { recursive: true })
  })

  it('nunca pisa los datos nuevos y no falla si no había anteriores', () => {
    const root = tmp()
    const [from, to] = [path.join(root, 'a'), path.join(root, 'b')]
    expect(() => carryOverUserData(from, to)).not.toThrow()
    fs.mkdirSync(from)
    fs.mkdirSync(to, { recursive: true })
    fs.writeFileSync(path.join(from, 'settings.json'), 'viejo')
    fs.writeFileSync(path.join(to, 'settings.json'), 'nuevo')
    carryOverUserData(from, to)
    expect(fs.readFileSync(path.join(to, 'settings.json'), 'utf8')).toBe('nuevo')
    fs.rmSync(root, { recursive: true })
  })

  it('el nombre anterior solo queda en identificadores de compatibilidad', () => {
    const lines = execFileSync('git', ['grep', '-n', '-i', '-E', 'neural[ -]?forge', '--', 'src', 'package.json', 'package-lock.json', 'electron-builder.yml', '.github', 'README.md', 'GUIA_DE_USO.md'], { encoding: 'utf8' })
      .split('\n')
      .filter((l) => l && !/neuralforge\.(edits|note)\/v1|appId: com\.neuralforge\.studio|LEGACY_NAME/.test(l))
    expect(lines).toEqual([])
    expect(JSON.parse(fs.readFileSync('package.json', 'utf8')).productName).toBe('Neuronal Studio')
  })
})

describe('instalador de Mac', () => {
  it('lleva firma local: sin ella, Apple Silicon dice que la app está dañada', () => {
    const yml = fs.readFileSync(path.join(__dirname, '../electron-builder.yml'), 'utf-8')
    expect(yml).toMatch(/^mac:[\s\S]*^ {2}identity: "-"\r?$[\s\S]*^ {2}hardenedRuntime: false/m)
  })
})
