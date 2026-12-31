export interface Sector {
  id: string
  name: string
  enabled: boolean
}

export interface Location {
  id: string
  name: string
  sector_id: string | null
  enabled: boolean
  lat: number | null
  lon: number | null
}

export const SCENE_TAGS = [
  'road',
  'intersection',
  'highway',
  'parking',
  'bridge',
  'pedestrian',
  'public-square',
  'airport',
  'rail',
  'waterfront',
  'panorama',
  'indoor',
] as const

export type SceneTag = (typeof SCENE_TAGS)[number]

export interface CameraAnalysis {
  description: string
  scene_tags: SceneTag[]
  source_fingerprint: string
  analyzed_at: string
  preview_path?: string | null
}

function imageUrlForPath(path: string): string {
  const encoded = path.split('/').map(encodeURIComponent).join('/')
  return `/api/images/${encoded}`
}

export function previewUrlForAnalysis(analysis: CameraAnalysis | null | undefined): string | null {
  if (!analysis?.preview_path) {
    return null
  }
  // Re-analysis overwrites the same preview file, so vary the URL to defeat the cached copy.
  return `${imageUrlForPath(analysis.preview_path)}?v=${encodeURIComponent(analysis.analyzed_at)}`
}

export interface Camera {
  id: string
  name: string
  lat: number | null
  lon: number | null
  source: string
  sector_id: string | null
  location_id: string | null
  enabled: boolean
  analysis: CameraAnalysis | null
}

interface ToolsConfig {
  internet: boolean
  weather: boolean
  annotations: boolean
}

export interface PreprocessingConfig {
  denoise: boolean
  clahe: boolean
  sharpen: boolean
}

export interface ModelReasoning {
  choices: string[]
  default: string
  locked: boolean
}

export interface ModelOption {
  id: string
  label: string
  enabled?: boolean
  max_images_per_request: number
  reasoning: ModelReasoning
  verbosity: ModelReasoning
}

export interface AppConfig {
  sectors: Sector[]
  locations: Location[]
  cameras: Camera[]
  tools: ToolsConfig
  preprocessing: PreprocessingConfig
  models: ModelOption[]
  model: string
  reasoning: Record<string, string>
  verbosity: Record<string, string>
}

const REASONING_LABELS: Record<string, string> = {
  default: 'Default',
  low: 'Low',
  medium: 'Medium',
  high: 'High',
  xhigh: 'Extra high',
  max: 'Max',
}

export function reasoningLabel(effort: string): string {
  return REASONING_LABELS[effort] ?? effort
}

export function controlForModel(
  modelId: string,
  models: ModelOption[],
  key: 'reasoning' | 'verbosity',
): ModelReasoning | null {
  return models.find((item) => item.id === modelId)?.[key] ?? null
}

export function selectableModels(models: ModelOption[]): ModelOption[] {
  return models.filter((item) => item.enabled !== false)
}

export function modelLabel(modelId: string | null | undefined, models: ModelOption[]): string | null {
  if (!modelId) {
    return null
  }
  return models.find((item) => item.id === modelId)?.label ?? modelId
}

export const UNASSIGNED_SECTOR_ID = 'unassigned'
export const UNASSIGNED_LOCATION_ID = 'unassigned'

export function createEmptySector(): Sector {
  return {
    id: crypto.randomUUID(),
    name: '',
    enabled: true,
  }
}

export function createEmptyLocation(sectorId: string): Location {
  return {
    id: crypto.randomUUID(),
    name: '',
    sector_id: sectorId,
    enabled: true,
    lat: null,
    lon: null,
  }
}

export function createEmptyCamera(sectorId: string, locationId: string): Camera {
  return {
    id: crypto.randomUUID(),
    name: '',
    lat: null,
    lon: null,
    source: '',
    sector_id: sectorId,
    location_id: locationId,
    enabled: true,
    analysis: null,
  }
}

function isCameraEffective(
  sector: Sector,
  location: Location,
  camera: Camera,
): boolean {
  return sector.enabled && location.enabled && camera.enabled
}

export function isCameraEffectivelyEnabled(config: AppConfig, camera: Camera): boolean {
  if (!camera.enabled) {
    return false
  }
  const location = config.locations.find((item) => item.id === camera.location_id)
  if (!location || !location.enabled) {
    return false
  }
  const sector = config.sectors.find((item) => item.id === camera.sector_id)
  return Boolean(sector?.enabled)
}

export function locationsInSector(sectorId: string, locations: Location[]): Location[] {
  return locations.filter((location) => location.sector_id === sectorId)
}

export function camerasInLocation(locationId: string, cameras: Camera[]): Camera[] {
  return cameras.filter((camera) => camera.location_id === locationId)
}

function camerasInSector(sectorId: string, cameras: Camera[]): Camera[] {
  return cameras.filter((camera) => camera.sector_id === sectorId)
}

export function countEffectiveCamerasInLocation(
  sector: Sector,
  location: Location,
  cameras: Camera[],
): number {
  return camerasInLocation(location.id, cameras).filter((camera) =>
    isCameraEffective(sector, location, camera),
  ).length
}

export function countEffectiveCameras(
  sector: Sector,
  locations: Location[],
  cameras: Camera[],
): number {
  return locationsInSector(sector.id, locations).reduce(
    (total, location) => total + countEffectiveCamerasInLocation(sector, location, cameras),
    0,
  )
}

export function canRemoveSector(
  sector: Sector,
  locations: Location[],
  cameras: Camera[],
): { ok: true } | { ok: false; reason: string } {
  if (sector.id === UNASSIGNED_SECTOR_ID) {
    return { ok: false, reason: 'The Unassigned sector cannot be removed.' }
  }
  const assignedLocations = locationsInSector(sector.id, locations)
  if (assignedLocations.length > 0) {
    return {
      ok: false,
      reason: `Cannot remove sector while ${assignedLocations.length} location(s) are still assigned.`,
    }
  }
  const assignedCameras = camerasInSector(sector.id, cameras)
  if (assignedCameras.length > 0) {
    return {
      ok: false,
      reason: `Cannot remove sector while ${assignedCameras.length} camera(s) are still assigned.`,
    }
  }
  return { ok: true }
}

export function canRemoveLocation(
  location: Location,
  cameras: Camera[],
): { ok: true } | { ok: false; reason: string } {
  if (location.id === UNASSIGNED_LOCATION_ID || location.id.endsWith('_unassigned')) {
    return { ok: false, reason: 'The Unassigned location cannot be removed.' }
  }
  const assigned = camerasInLocation(location.id, cameras)
  if (assigned.length > 0) {
    return {
      ok: false,
      reason: `Cannot remove location while ${assigned.length} camera(s) are still assigned.`,
    }
  }
  return { ok: true }
}
