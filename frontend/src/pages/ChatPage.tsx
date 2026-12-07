import Alert from '@mui/material/Alert'
import Box from '@mui/material/Box'
import CircularProgress from '@mui/material/CircularProgress'
import CssBaseline from '@mui/material/CssBaseline'
import Drawer from '@mui/material/Drawer'
import { ThemeProvider, createTheme } from '@mui/material/styles'
import useMediaQuery from '@mui/material/useMediaQuery'
import { useCallback, useEffect, useState } from 'react'
import { ChatPanel } from '../features/chat/ChatPanel'
import { useChat } from '../features/chat/useChat'
import { ConfigPanel } from '../features/config/ConfigPanel'
import { useConfig } from '../features/config/useConfig'
import type { AppConfig } from '../shared/models/config'

const theme = createTheme({
  palette: {
    mode: 'light',
    primary: {
      main: '#1565c0',
    },
  },
})

export function ChatPage() {
  const [bootError, setBootError] = useState<string | null>(null)
  const [isBooting, setIsBooting] = useState(true)
  const [configOpen, setConfigOpen] = useState(false)
  const narrowLayout = useMediaQuery('(max-width:959.95px)')

  const {
    config,
    isLoading: configLoading,
    isSaving,
    isDirty,
    error: configError,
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
  } = useConfig()

  const {
    messages,
    suggestions,
    isSending,
    progressDetail,
    error: chatError,
    initConversation,
    startNewConversation,
    refreshConversation,
    sendMessage,
    conversationId,
  } = useChat()

  useEffect(() => {
    let cancelled = false

    async function boot() {
      setIsBooting(true)
      setBootError(null)
      try {
        await loadConfig()
        await initConversation()
      } catch (err) {
        if (!cancelled) {
          setBootError(err instanceof Error ? err.message : 'Failed to initialize app')
        }
      } finally {
        if (!cancelled) {
          setIsBooting(false)
        }
      }
    }

    void boot()

    return () => {
      cancelled = true
    }
  }, [loadConfig, initConversation])

  useEffect(() => {
    if (!isDirty) {
      return
    }
    const onBeforeUnload = (event: BeforeUnloadEvent) => {
      event.preventDefault()
      event.returnValue = ''
    }
    window.addEventListener('beforeunload', onBeforeUnload)
    return () => window.removeEventListener('beforeunload', onBeforeUnload)
  }, [isDirty])

  const handleSaveConfig = useCallback(async () => {
    if (!config) {
      return
    }
    await saveConfig(config)
    await refreshConversation()
  }, [config, saveConfig, refreshConversation])

  const handleToggleTool = useCallback(
    async (key: keyof AppConfig['tools'], value: boolean) => {
      try {
        await setToolEnabled(key, value)
        await refreshConversation()
      } catch {
        await loadConfig()
      }
    },
    [setToolEnabled, loadConfig, refreshConversation],
  )

  const handleTogglePreprocessing = useCallback(
    async (key: keyof AppConfig['preprocessing'], value: boolean) => {
      try {
        await setPreprocessingEnabled(key, value)
        await refreshConversation()
      } catch {
        await loadConfig()
      }
    },
    [setPreprocessingEnabled, loadConfig, refreshConversation],
  )

  const handleToggleSectorEnabled = useCallback(
    async (sectorId: string, enabled: boolean) => {
      try {
        await setSectorEnabled(sectorId, enabled)
        await refreshConversation()
      } catch {
        await loadConfig()
      }
    },
    [setSectorEnabled, loadConfig, refreshConversation],
  )

  const handleToggleLocationEnabled = useCallback(
    async (locationId: string, enabled: boolean) => {
      try {
        await setLocationEnabled(locationId, enabled)
        await refreshConversation()
      } catch {
        await loadConfig()
      }
    },
    [setLocationEnabled, loadConfig, refreshConversation],
  )

  const handleToggleCameraEnabled = useCallback(
    async (cameraId: string, enabled: boolean) => {
      try {
        await setCameraEnabled(cameraId, enabled)
        await refreshConversation()
      } catch {
        await loadConfig()
      }
    },
    [setCameraEnabled, loadConfig, refreshConversation],
  )

  if (isBooting) {
    return (
      <ThemeProvider theme={theme}>
        <CssBaseline />
        <Box
          sx={{
            height: '100vh',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            flexDirection: 'column',
            gap: 2,
          }}
        >
          <CircularProgress />
          <Box component="span" sx={{ color: 'text.secondary' }}>
            Loading…
          </Box>
        </Box>
      </ThemeProvider>
    )
  }

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <Box sx={{ height: '100vh', display: 'flex', flexDirection: 'column' }}>
        {bootError && (
          <Alert severity="error" sx={{ borderRadius: 0 }}>
            {bootError}
          </Alert>
        )}
        <Box sx={{ flex: 1, display: 'flex', minHeight: 0 }}>
          <Box sx={{ flex: 1, minWidth: narrowLayout ? 0 : 520 }}>
            <ChatPanel
              messages={messages}
              suggestions={suggestions}
              isSending={isSending}
              progressDetail={progressDetail}
              error={chatError}
              ready={conversationId !== null && !bootError}
              models={config?.models ?? []}
              selectedModel={config?.model ?? ''}
              selectedReasoning={config?.reasoning?.[config.model] ?? 'default'}
              selectedVerbosity={config?.verbosity?.[config.model] ?? 'medium'}
              onSelectModel={(modelId) => void setModel(modelId)}
              onSelectReasoning={(effort) => void setReasoning(effort)}
              onSelectVerbosity={(level) => void setVerbosity(level)}
              onSend={sendMessage}
              onNewChat={() => void startNewConversation()}
              onOpenConfig={narrowLayout ? () => setConfigOpen(true) : undefined}
              showAnnotations={config?.tools.annotations ?? false}
            />
          </Box>
          {!narrowLayout && (
            <Box sx={{ width: 420, flexShrink: 0 }}>
              <ConfigPanel
                config={config}
                isLoading={configLoading}
                isSaving={isSaving}
                isDirty={isDirty}
                error={configError}
                onSave={handleSaveConfig}
                onToggleTool={handleToggleTool}
                onTogglePreprocessing={handleTogglePreprocessing}
                onUpdateCamera={updateCamera}
                onAddCamera={addCamera}
                onRemoveCamera={removeCamera}
                onMoveCamera={moveCamera}
                onUpdateSector={updateSector}
                onAddSector={addSector}
                onRemoveSector={removeSector}
                onUpdateLocation={updateLocation}
                onAddLocation={addLocation}
                onRemoveLocation={removeLocation}
                onToggleSectorEnabled={handleToggleSectorEnabled}
                onToggleLocationEnabled={handleToggleLocationEnabled}
                onToggleCameraEnabled={handleToggleCameraEnabled}
                analysisStates={analysisStates}
                onAnalyzeCamera={(cameraId) => void analyzeCameras([cameraId])}
                onAnalyzeMissing={() => void analyzeMissingCameras()}
                onAnalyzeAll={() => void analyzeAllCameras()}
              />
            </Box>
          )}
          <Drawer
            anchor="right"
            open={narrowLayout && configOpen}
            onClose={() => setConfigOpen(false)}
            slotProps={{ paper: { sx: { width: 'min(420px, 100vw)' } } }}
          >
            <ConfigPanel
              config={config}
              isLoading={configLoading}
              isSaving={isSaving}
              isDirty={isDirty}
              error={configError}
              onSave={handleSaveConfig}
              onToggleTool={handleToggleTool}
              onTogglePreprocessing={handleTogglePreprocessing}
              onUpdateCamera={updateCamera}
              onAddCamera={addCamera}
              onRemoveCamera={removeCamera}
              onMoveCamera={moveCamera}
              onUpdateSector={updateSector}
              onAddSector={addSector}
              onRemoveSector={removeSector}
              onUpdateLocation={updateLocation}
              onAddLocation={addLocation}
              onRemoveLocation={removeLocation}
              onToggleSectorEnabled={handleToggleSectorEnabled}
              onToggleLocationEnabled={handleToggleLocationEnabled}
              onToggleCameraEnabled={handleToggleCameraEnabled}
              analysisStates={analysisStates}
              onAnalyzeCamera={(cameraId) => void analyzeCameras([cameraId])}
              onAnalyzeMissing={() => void analyzeMissingCameras()}
              onAnalyzeAll={() => void analyzeAllCameras()}
              onClose={() => setConfigOpen(false)}
            />
          </Drawer>
        </Box>
      </Box>
    </ThemeProvider>
  )
}
