import { useCallback, useState } from 'react'
import { analyzeCamera as requestCameraAnalysis, getConfig, putConfig } from '../../shared/api/configApi'
import type { AppConfig, Camera, Location, Sector } from '../../shared/models/config'
import {
  createEmptyCamera,
  createEmptyLocation,
  createEmptySector,
  isCameraEffectivelyEnabled,
} from '../../shared/models/config'

interface UseConfigResult {
  config: AppConfig | null
  isLoading: boolean
  isSaving: boolean
  isDirty: boolean
  error: string | null
  loadConfig: () => Promise<void>
  saveConfig: (next: AppConfig) => Promise<void>
  updateCamera: (cameraId: string, camera: Camera) => void
  addCamera: (sectorId: string, locationId: string) => void
  removeCamera: (cameraId: string) => void
  moveCamera: (cameraId: string, locationId: string, sectorId: string) => void
  updateSector: (sectorId: string, sector: Sector) => void
  addSector: () => void
  removeSector: (sectorId: string) => void
  updateLocation: (locationId: string, location: Location) => void
  addLocation: (sectorId: string) => void
  removeLocation: (locationId: string) => void
  setSectorEnabled: (sectorId: string, enabled: boolean) => Promise<void>
  setLocationEnabled: (locationId: string, enabled: boolean) => Promise<void>
  setCameraEnabled: (cameraId: string, enabled: boolean) => Promise<void>
  setToolEnabled: (key: keyof AppConfig['tools'], value: boolean) => Promise<void>
  setPreprocessingEnabled: (key: keyof AppConfig['preprocessing'], value: boolean) => Promise<void>
  setModel: (modelId: string) => Promise<void>
  setReasoning: (effort: string) => Promise<void>
  setVerbosity: (level: string) => Promise<void>
  analysisStates: Record<string, CameraAnalysisState>
  analyzeCameras: (cameraIds: string[]) => Promise<void>
  analyzeMissingCameras: () => Promise<void>
  analyzeAllCameras: () => Promise<void>
}

export interface CameraAnalysisState {
  status: 'queued' | 'analyzing' | 'failed' | 'ready'
  error?: string
}

function updateById<T extends { id: string }>(items: T[], id: string, next: T): T[] {
  return items.map((item) => (item.id === id ? next : item))
}

function applyEnabledFlags(current: AppConfig, saved: AppConfig): AppConfig {
  const sectorEnabled = new Map(saved.sectors.map((sector) => [sector.id, sector.enabled]))
  const locationEnabled = new Map(saved.locations.map((location) => [location.id, location.enabled]))
  const cameraEnabled = new Map(saved.cameras.map((camera) => [camera.id, camera.enabled]))
  return {
    ...current,
    sectors: current.sectors.map((sector) =>
      sectorEnabled.has(sector.id) ? { ...sector, enabled: sectorEnabled.get(sector.id)! } : sector,
    ),
    locations: current.locations.map((location) =>
      locationEnabled.has(location.id)
        ? { ...location, enabled: locationEnabled.get(location.id)! }
        : location,
    ),
    cameras: current.cameras.map((camera) =>
      cameraEnabled.has(camera.id) ? { ...camera, enabled: cameraEnabled.get(camera.id)! } : camera,
    ),
    tools: saved.tools,
    preprocessing: saved.preprocessing,
    models: saved.models,
    model: saved.model,
    reasoning: saved.reasoning,
    verbosity: saved.verbosity,
  }
}

export function useConfig(): UseConfigResult {
  const [config, setConfig] = useState<AppConfig | null>(null)
  const [savedConfig, setSavedConfig] = useState<AppConfig | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [isSaving, setIsSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [analysisStates, setAnalysisStates] = useState<Record<string, CameraAnalysisState>>({})

  const analyzeCameras = useCallback(async (cameraIds: string[]) => {
    const uniqueIds = [...new Set(cameraIds)]
    if (!uniqueIds.length) {
      return
    }
    setAnalysisStates((current) => {
      const next: Record<string, CameraAnalysisState> = {}
      Object.entries(current).forEach(([id, state]) => {
        if (state.status === 'queued' || state.status === 'analyzing') {
          next[id] = state
        }
      })
      uniqueIds.forEach((id) => {
        next[id] = { status: 'queued' }
      })
      return next
    })
    for (const cameraId of uniqueIds) {
      setAnalysisStates((current) => ({
        ...current,
        [cameraId]: { status: 'analyzing' },
      }))
      try {
        const analyzed = await requestCameraAnalysis(cameraId)
        const mergeAnalyzed = (current: AppConfig | null) =>
          current
            ? {
                ...current,
                cameras: current.cameras.map((camera) =>
                  camera.id === cameraId ? { ...camera, analysis: analyzed.analysis } : camera,
                ),
              }
            : current
        setConfig(mergeAnalyzed)
        setSavedConfig(mergeAnalyzed)
        setAnalysisStates((current) => ({
          ...current,
          [cameraId]: { status: 'ready' },
        }))
      } catch (err) {
        setAnalysisStates((current) => ({
          ...current,
          [cameraId]: {
            status: 'failed',
            error: err instanceof Error ? err.message : 'Camera analysis failed',
          },
        }))
      }
    }
  }, [])

  const loadConfig = useCallback(async () => {
    setIsLoading(true)
    setError(null)
    try {
      const loaded = await getConfig()
      setConfig(loaded)
      setSavedConfig(loaded)
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to load config'
      setError(message)
      throw err instanceof Error ? err : new Error(message)
    } finally {
      setIsLoading(false)
    }
  }, [])

  const saveConfig = useCallback(async (next: AppConfig) => {
    setIsSaving(true)
    setError(null)
    try {
      const previous = savedConfig
      const saved = await putConfig(next)
      setConfig(saved)
      setSavedConfig(saved)
      const previousById = new Map(previous?.cameras.map((camera) => [camera.id, camera]))
      const needsAutomaticAnalysis = saved.cameras
        .filter((camera) => {
          const old = previousById.get(camera.id)
          return camera.source.trim() && (!old || old.source !== camera.source)
        })
        .map((camera) => camera.id)
      void analyzeCameras(needsAutomaticAnalysis)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save config')
      throw err
    } finally {
      setIsSaving(false)
    }
  }, [analyzeCameras, savedConfig])

  const updateCamera = useCallback((cameraId: string, camera: Camera) => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        cameras: updateById(
          current.cameras,
          cameraId,
          current.cameras.find((item) => item.id === cameraId)?.source !== camera.source
            ? { ...camera, analysis: null }
            : camera,
        ),
      }
    })
  }, [])

  const analyzableCameraIds = useCallback(() => {
    if (!config) {
      return []
    }
    return config.cameras
      .filter((camera) => camera.source.trim() && isCameraEffectivelyEnabled(config, camera))
      .map((camera) => camera.id)
  }, [config])

  const analyzeMissingCameras = useCallback(async () => {
    if (!config) {
      return
    }
    const missing = config.cameras
      .filter(
        (camera) =>
          camera.source.trim() && !camera.analysis && isCameraEffectivelyEnabled(config, camera),
      )
      .map((camera) => camera.id)
    await analyzeCameras(missing)
  }, [analyzeCameras, config])

  const analyzeAllCameras = useCallback(async () => {
    await analyzeCameras(analyzableCameraIds())
  }, [analyzeCameras, analyzableCameraIds])

  const addCamera = useCallback((sectorId: string, locationId: string) => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        cameras: [...current.cameras, createEmptyCamera(sectorId, locationId)],
      }
    })
  }, [])

  const removeCamera = useCallback((cameraId: string) => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        cameras: current.cameras.filter((camera) => camera.id !== cameraId),
      }
    })
  }, [])

  const moveCamera = useCallback((cameraId: string, locationId: string, sectorId: string) => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        cameras: current.cameras.map((camera) =>
          camera.id === cameraId
            ? { ...camera, location_id: locationId, sector_id: sectorId }
            : camera,
        ),
      }
    })
  }, [])

  const updateSector = useCallback((sectorId: string, sector: Sector) => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        sectors: updateById(current.sectors, sectorId, sector),
      }
    })
  }, [])

  const addSector = useCallback(() => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        sectors: [...current.sectors, createEmptySector()],
      }
    })
  }, [])

  const removeSector = useCallback((sectorId: string) => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        sectors: current.sectors.filter((sector) => sector.id !== sectorId),
      }
    })
  }, [])

  const updateLocation = useCallback((locationId: string, location: Location) => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        locations: updateById(current.locations, locationId, location),
      }
    })
  }, [])

  const addLocation = useCallback((sectorId: string) => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        locations: [...current.locations, createEmptyLocation(sectorId)],
      }
    })
  }, [])

  const removeLocation = useCallback((locationId: string) => {
    setConfig((current) => {
      if (!current) {
        return current
      }
      return {
        ...current,
        locations: current.locations.filter((location) => location.id !== locationId),
      }
    })
  }, [])

  const setSectorEnabled = useCallback(
    async (sectorId: string, enabled: boolean) => {
      if (!config) {
        return
      }
      const previous = config
      const nextLocal: AppConfig = {
        ...config,
        sectors: config.sectors.map((sector) =>
          sector.id === sectorId ? { ...sector, enabled } : sector,
        ),
      }
      setConfig(nextLocal)
      if (!savedConfig || !savedConfig.sectors.some((sector) => sector.id === sectorId)) {
        return
      }
      const payload: AppConfig = {
        ...savedConfig,
        sectors: savedConfig.sectors.map((sector) =>
          sector.id === sectorId ? { ...sector, enabled } : sector,
        ),
      }
      setError(null)
      try {
        const saved = await putConfig(payload)
        setSavedConfig(saved)
        setConfig((current) => (current ? applyEnabledFlags(current, saved) : saved))
      } catch (err) {
        setConfig(previous)
        const message = err instanceof Error ? err.message : 'Failed to save config'
        setError(message)
        throw err instanceof Error ? err : new Error(message)
      }
    },
    [config, savedConfig],
  )

  const setLocationEnabled = useCallback(
    async (locationId: string, enabled: boolean) => {
      if (!config) {
        return
      }
      const previous = config
      const nextLocal: AppConfig = {
        ...config,
        locations: config.locations.map((location) =>
          location.id === locationId ? { ...location, enabled } : location,
        ),
      }
      setConfig(nextLocal)
      if (!savedConfig || !savedConfig.locations.some((location) => location.id === locationId)) {
        return
      }
      const payload: AppConfig = {
        ...savedConfig,
        locations: savedConfig.locations.map((location) =>
          location.id === locationId ? { ...location, enabled } : location,
        ),
      }
      setError(null)
      try {
        const saved = await putConfig(payload)
        setSavedConfig(saved)
        setConfig((current) => (current ? applyEnabledFlags(current, saved) : saved))
      } catch (err) {
        setConfig(previous)
        const message = err instanceof Error ? err.message : 'Failed to save config'
        setError(message)
        throw err instanceof Error ? err : new Error(message)
      }
    },
    [config, savedConfig],
  )

  const setCameraEnabled = useCallback(
    async (cameraId: string, enabled: boolean) => {
      if (!config) {
        return
      }
      const previous = config
      const nextLocal: AppConfig = {
        ...config,
        cameras: config.cameras.map((camera) =>
          camera.id === cameraId ? { ...camera, enabled } : camera,
        ),
      }
      setConfig(nextLocal)
      if (!savedConfig || !savedConfig.cameras.some((camera) => camera.id === cameraId)) {
        return
      }
      const payload: AppConfig = {
        ...savedConfig,
        cameras: savedConfig.cameras.map((camera) =>
          camera.id === cameraId ? { ...camera, enabled } : camera,
        ),
      }
      setError(null)
      try {
        const saved = await putConfig(payload)
        setSavedConfig(saved)
        setConfig((current) => (current ? applyEnabledFlags(current, saved) : saved))
      } catch (err) {
        setConfig(previous)
        const message = err instanceof Error ? err.message : 'Failed to save config'
        setError(message)
        throw err instanceof Error ? err : new Error(message)
      }
    },
    [config, savedConfig],
  )

  const setModel = useCallback(
    async (modelId: string) => {
      if (!config || !savedConfig) {
        return
      }
      const previous = config
      setConfig({ ...config, model: modelId })
      setError(null)
      try {
        const saved = await putConfig({ ...savedConfig, model: modelId })
        setSavedConfig(saved)
        setConfig((current) =>
          current
            ? {
                ...current,
                model: saved.model,
                models: saved.models,
                reasoning: saved.reasoning,
                verbosity: saved.verbosity,
              }
            : saved,
        )
      } catch (err) {
        setConfig(previous)
        const message = err instanceof Error ? err.message : 'Failed to save config'
        setError(message)
        throw err instanceof Error ? err : new Error(message)
      }
    },
    [config, savedConfig],
  )

  const setReasoning = useCallback(
    async (effort: string) => {
      if (!config || !savedConfig) {
        return
      }
      const option = config.models.find((item) => item.id === config.model)
      if (!option || option.reasoning.locked || !option.reasoning.choices.includes(effort)) {
        return
      }
      const previous = config
      const reasoning = { ...config.reasoning, [config.model]: effort }
      setConfig({ ...config, reasoning })
      setError(null)
      try {
        const saved = await putConfig({
          ...savedConfig,
          model: config.model,
          reasoning: { ...savedConfig.reasoning, [config.model]: effort },
        })
        setSavedConfig(saved)
        setConfig((current) => (current ? { ...current, reasoning: saved.reasoning } : saved))
      } catch (err) {
        setConfig(previous)
        const message = err instanceof Error ? err.message : 'Failed to save config'
        setError(message)
        throw err instanceof Error ? err : new Error(message)
      }
    },
    [config, savedConfig],
  )

  const setVerbosity = useCallback(
    async (level: string) => {
      if (!config || !savedConfig) {
        return
      }
      const option = config.models.find((item) => item.id === config.model)
      if (!option || option.verbosity.locked || !option.verbosity.choices.includes(level)) {
        return
      }
      const previous = config
      const verbosity = { ...config.verbosity, [config.model]: level }
      setConfig({ ...config, verbosity })
      setError(null)
      try {
        const saved = await putConfig({
          ...savedConfig,
          model: config.model,
          verbosity: { ...savedConfig.verbosity, [config.model]: level },
        })
        setSavedConfig(saved)
        setConfig((current) => (current ? { ...current, verbosity: saved.verbosity } : saved))
      } catch (err) {
        setConfig(previous)
        const message = err instanceof Error ? err.message : 'Failed to save config'
        setError(message)
        throw err instanceof Error ? err : new Error(message)
      }
    },
    [config, savedConfig],
  )

  const setToolEnabled = useCallback(
    async (key: keyof AppConfig['tools'], value: boolean) => {
      if (!config) {
        return
      }
      const previous = config
      const nextLocal: AppConfig = {
        ...config,
        tools: { ...config.tools, [key]: value },
      }
      setConfig(nextLocal)
      if (!savedConfig) {
        return
      }
      const payload: AppConfig = {
        ...savedConfig,
        tools: { ...savedConfig.tools, [key]: value },
      }
      setError(null)
      try {
        const saved = await putConfig(payload)
        setSavedConfig(saved)
        setConfig((current) =>
          current ? { ...current, tools: saved.tools } : saved,
        )
      } catch (err) {
        setConfig(previous)
        const message = err instanceof Error ? err.message : 'Failed to save config'
        setError(message)
        throw err instanceof Error ? err : new Error(message)
      }
    },
    [config, savedConfig],
  )

  const setPreprocessingEnabled = useCallback(
    async (key: keyof AppConfig['preprocessing'], value: boolean) => {
      if (!config) {
        return
      }
      const previous = config
      const nextLocal: AppConfig = {
        ...config,
        preprocessing: { ...config.preprocessing, [key]: value },
      }
      setConfig(nextLocal)
      if (!savedConfig) {
        return
      }
      const payload: AppConfig = {
        ...savedConfig,
        preprocessing: { ...savedConfig.preprocessing, [key]: value },
      }
      setError(null)
      try {
        const saved = await putConfig(payload)
        setSavedConfig(saved)
        setConfig((current) =>
          current ? { ...current, preprocessing: saved.preprocessing } : saved,
        )
      } catch (err) {
        setConfig(previous)
        const message = err instanceof Error ? err.message : 'Failed to save config'
        setError(message)
        throw err instanceof Error ? err : new Error(message)
      }
    },
    [config, savedConfig],
  )

  return {
    config,
    isLoading,
    isSaving,
    isDirty:
      config !== null &&
      savedConfig !== null &&
      JSON.stringify(config) !== JSON.stringify(savedConfig),
    error,
    loadConfig,
    saveConfig,
    updateCamera,
    addCamera,
    removeCamera,
    moveCamera,
    updateSector,
    addSector,
    removeSector,
    updateLocation,
    addLocation,
    removeLocation,
    setSectorEnabled,
    setLocationEnabled,
    setCameraEnabled,
    setToolEnabled,
    setPreprocessingEnabled,
    setModel,
    setReasoning,
    setVerbosity,
    analysisStates,
    analyzeCameras,
    analyzeMissingCameras,
    analyzeAllCameras,
  }
}
