import Accordion from '@mui/material/Accordion'
import AccordionDetails from '@mui/material/AccordionDetails'
import AccordionSummary from '@mui/material/AccordionSummary'
import Alert from '@mui/material/Alert'
import Box from '@mui/material/Box'
import Button from '@mui/material/Button'
import CircularProgress from '@mui/material/CircularProgress'
import Dialog from '@mui/material/Dialog'
import DialogActions from '@mui/material/DialogActions'
import DialogContent from '@mui/material/DialogContent'
import DialogContentText from '@mui/material/DialogContentText'
import DialogTitle from '@mui/material/DialogTitle'
import FormControlLabel from '@mui/material/FormControlLabel'
import LinearProgress from '@mui/material/LinearProgress'
import Switch from '@mui/material/Switch'
import Typography from '@mui/material/Typography'
import { useState } from 'react'
import type { AppConfig, Camera, Location, Sector } from '../../shared/models/config'
import {
  UNASSIGNED_SECTOR_ID,
  isCameraEffectivelyEnabled,
  locationsInSector,
  previewUrlForAnalysis,
} from '../../shared/models/config'
import { SectorAccordion } from './SectorAccordion'
import type { CameraAnalysisState } from './useConfig'

interface ConfigPanelProps {
  config: AppConfig | null
  isLoading: boolean
  isSaving: boolean
  isDirty?: boolean
  error: string | null
  onSave: () => void
  onToggleTool: (key: keyof AppConfig['tools'], value: boolean) => void
  onTogglePreprocessing: (key: keyof AppConfig['preprocessing'], value: boolean) => void
  onUpdateCamera: (cameraId: string, camera: Camera) => void
  onAddCamera: (sectorId: string, locationId: string) => void
  onRemoveCamera: (cameraId: string) => void
  onMoveCamera: (cameraId: string, locationId: string, sectorId: string) => void
  onUpdateSector: (sectorId: string, sector: Sector) => void
  onAddSector: () => void
  onRemoveSector: (sectorId: string) => void
  onUpdateLocation: (locationId: string, location: Location) => void
  onAddLocation: (sectorId: string) => void
  onRemoveLocation: (locationId: string) => void
  onToggleSectorEnabled: (sectorId: string, enabled: boolean) => void
  onToggleLocationEnabled: (locationId: string, enabled: boolean) => void
  onToggleCameraEnabled: (cameraId: string, enabled: boolean) => void
  analysisStates: Record<string, CameraAnalysisState>
  onAnalyzeCamera: (cameraId: string) => void
  onAnalyzeMissing: () => void
  onAnalyzeAll: () => void
  onClose?: () => void
}

export function ConfigPanel({
  config,
  isLoading,
  isSaving,
  isDirty = false,
  error,
  onSave,
  onToggleTool,
  onTogglePreprocessing,
  onUpdateCamera,
  onAddCamera,
  onRemoveCamera,
  onMoveCamera,
  onUpdateSector,
  onAddSector,
  onRemoveSector,
  onUpdateLocation,
  onAddLocation,
  onRemoveLocation,
  onToggleSectorEnabled,
  onToggleLocationEnabled,
  onToggleCameraEnabled,
  analysisStates,
  onAnalyzeCamera,
  onAnalyzeMissing,
  onAnalyzeAll,
  onClose,
}: ConfigPanelProps) {
  const [expandedSectors, setExpandedSectors] = useState<Record<string, boolean>>({})
  const [expandedLocations, setExpandedLocations] = useState<Record<string, boolean>>({})
  const [previewCamera, setPreviewCamera] = useState<Camera | null>(null)
  const [confirmAnalyzeAll, setConfirmAnalyzeAll] = useState(false)
  const [dismissedSummaryKey, setDismissedSummaryKey] = useState<string | null>(null)

  const canSave =
    config !== null &&
    config.sectors.every((sector) => sector.name.trim()) &&
    config.locations.every((location) => location.name.trim()) &&
    config.cameras.every((camera) => camera.source.trim())
  const analysisEntries = Object.entries(analysisStates)
  const analysisTotal = analysisEntries.length
  const analysisCompleted = analysisEntries.filter(
    ([, state]) => state.status === 'ready' || state.status === 'failed',
  ).length
  const failedAnalysisEntries = analysisEntries.filter(([, state]) => state.status === 'failed')
  const analysisFailed = failedAnalysisEntries.length
  const failedCameraDetails = failedAnalysisEntries.map(([id, state]) => {
    const name = config?.cameras.find((camera) => camera.id === id)?.name || id
    return { id, name, error: state.error }
  })
  const activeAnalysisEntry = analysisEntries.find(([, state]) => state.status === 'analyzing')
  const activeAnalysisCameraName = activeAnalysisEntry
    ? (config?.cameras.find((camera) => camera.id === activeAnalysisEntry[0])?.name ||
      activeAnalysisEntry[0])
    : null
  const analysisProgress =
    analysisTotal > 0 ? Math.round((analysisCompleted / analysisTotal) * 100) : 0
  const isAnalyzing = analysisEntries.some(
    ([, state]) => state.status === 'queued' || state.status === 'analyzing',
  )
  const analysisSummaryKey = analysisEntries.map(([id, state]) => `${id}:${state.status}`).join('|')
  const showAnalysisSummary =
    !isAnalyzing && analysisTotal > 0 && dismissedSummaryKey !== analysisSummaryKey
  const analyzableCount =
    config?.cameras.filter(
      (camera) => camera.source.trim() && isCameraEffectivelyEnabled(config, camera),
    ).length ?? 0
  const canAnalyzeMissing =
    config !== null &&
    !isSaving &&
    !isAnalyzing &&
    config.cameras.some(
      (camera) =>
        !camera.analysis && camera.source.trim() && isCameraEffectivelyEnabled(config, camera),
    )
  const canAnalyzeAll = config !== null && !isSaving && !isAnalyzing && analyzableCount > 0

  const isSectorExpanded = (sectorId: string) => expandedSectors[sectorId] ?? true
  const previewUrl = previewUrlForAnalysis(previewCamera?.analysis)

  return (
    <Box
      sx={{
        display: 'flex',
        flexDirection: 'column',
        height: '100%',
        borderLeft: 1,
        borderColor: 'divider',
        bgcolor: 'background.paper',
      }}
    >
      <Box
        sx={{
          px: 2,
          py: 1.5,
          borderBottom: 1,
          borderColor: 'divider',
          display: 'flex',
          alignItems: 'center',
          gap: 1,
        }}
      >
        <Typography variant="h6">Configuration</Typography>
        {onClose && (
          <Button size="small" onClick={onClose} sx={{ ml: 'auto' }}>
            Close
          </Button>
        )}
      </Box>

      <Box sx={{ flex: 1, overflow: 'auto', px: 2, py: 2 }}>
        {isLoading && (
          <Box sx={{ display: 'flex', justifyContent: 'center', py: 4 }}>
            <CircularProgress size={28} />
          </Box>
        )}

        {error && (
          <Alert severity="error" sx={{ mb: 2 }}>
            {error}
          </Alert>
        )}

        {config && !isLoading && (
          <>
            <Typography variant="subtitle2" sx={{ mb: 1 }}>
              Sectors, locations & cameras
            </Typography>
            {config.sectors
              .filter(
                (sector) =>
                  sector.id !== UNASSIGNED_SECTOR_ID ||
                  locationsInSector(sector.id, config.locations).length > 0,
              )
              .map((sector) => (
                <SectorAccordion
                  key={sector.id}
                  sector={sector}
                  locations={config.locations}
                  cameras={config.cameras}
                  expanded={isSectorExpanded(sector.id)}
                  expandedLocations={expandedLocations}
                  onExpandedChange={(expanded) =>
                    setExpandedSectors((current) => ({ ...current, [sector.id]: expanded }))
                  }
                  onLocationExpandedChange={(locationId, expanded) =>
                    setExpandedLocations((current) => ({ ...current, [locationId]: expanded }))
                  }
                  onSectorChange={(next) => onUpdateSector(sector.id, next)}
                  onSectorEnabledChange={(enabled) => onToggleSectorEnabled(sector.id, enabled)}
                  onRemoveSector={() => onRemoveSector(sector.id)}
                  onAddLocation={() => onAddLocation(sector.id)}
                  onUpdateLocation={onUpdateLocation}
                  onRemoveLocation={onRemoveLocation}
                  onToggleLocationEnabled={onToggleLocationEnabled}
                  onAddCamera={(locationId) => onAddCamera(sector.id, locationId)}
                  onUpdateCamera={onUpdateCamera}
                  onMoveCamera={onMoveCamera}
                  onToggleCameraEnabled={onToggleCameraEnabled}
                  onRemoveCamera={onRemoveCamera}
                  analysisStates={analysisStates}
                  onAnalyzeCamera={onAnalyzeCamera}
                  onPreviewCamera={setPreviewCamera}
                />
              ))}
            <Button variant="outlined" fullWidth onClick={onAddSector} sx={{ mb: 1 }}>
              Add sector
            </Button>
            <Box sx={{ display: 'flex', gap: 1, mb: analysisTotal > 0 ? 1 : 2 }}>
              <Button
                size="small"
                variant="outlined"
                fullWidth
                onClick={onAnalyzeMissing}
                disabled={!canAnalyzeMissing}
              >
                Analyze missing
              </Button>
              <Button
                size="small"
                variant="outlined"
                fullWidth
                onClick={() => setConfirmAnalyzeAll(true)}
                disabled={!canAnalyzeAll}
              >
                Re-analyze all
              </Button>
            </Box>

            {isAnalyzing && analysisTotal > 0 && (
              <Box sx={{ mb: 2 }}>
                <Typography variant="caption" color="text.secondary" noWrap sx={{ display: 'block' }}>
                  Analyzing cameras ({analysisCompleted}/{analysisTotal})
                  {activeAnalysisCameraName ? ` — ${activeAnalysisCameraName}` : ''}...
                </Typography>
                <LinearProgress
                  variant="determinate"
                  value={analysisProgress}
                  sx={{ mt: 0.5, height: 6, borderRadius: 1 }}
                />
              </Box>
            )}

            {showAnalysisSummary && (
              <Alert
                severity={analysisFailed > 0 ? 'warning' : 'success'}
                onClose={() => setDismissedSummaryKey(analysisSummaryKey)}
                sx={{ mb: 2, py: 0.25 }}
              >
                {analysisFailed === 0 ? (
                  `Analysis complete (${analysisCompleted}/${analysisTotal} ${analysisTotal === 1 ? 'camera' : 'cameras'} updated).`
                ) : (
                  <Box>
                    <Typography variant="body2">
                      Analysis finished: {analysisCompleted - analysisFailed}/{analysisTotal}{' '}
                      succeeded, {analysisFailed} failed.
                    </Typography>
                    <Box component="ul" sx={{ m: 0, mt: 0.5, pl: 2 }}>
                      {failedCameraDetails.map((item) => (
                        <Typography key={item.id} component="li" variant="caption">
                          <strong>{item.name}</strong>
                          {item.error ? `: ${item.error}` : ''}
                        </Typography>
                      ))}
                    </Box>
                  </Box>
                )}
              </Alert>
            )}

            <Accordion
              defaultExpanded={false}
              disableGutters
              sx={{
                border: 1,
                borderColor: 'divider',
                '&::before': { display: 'none' },
              }}
            >
              <AccordionSummary expandIcon={<span aria-hidden>▾</span>}>
                <Typography variant="subtitle2">Tools</Typography>
              </AccordionSummary>
              <AccordionDetails sx={{ pt: 0 }}>
                <FormControlLabel
                  control={
                    <Switch
                      checked={config.tools.internet}
                      onChange={(_, checked) => onToggleTool('internet', checked)}
                      disabled={isSaving}
                    />
                  }
                  label="Internet search"
                />
                <FormControlLabel
                  control={
                    <Switch
                      checked={config.tools.weather}
                      onChange={(_, checked) => onToggleTool('weather', checked)}
                      disabled={isSaving}
                    />
                  }
                  label="Weather"
                />
                <FormControlLabel
                  control={
                    <Switch
                      checked={config.tools.annotations}
                      onChange={(_, checked) => onToggleTool('annotations', checked)}
                      disabled={isSaving}
                    />
                  }
                  label="Image annotations"
                />
              </AccordionDetails>
            </Accordion>

            <Accordion
              defaultExpanded={false}
              disableGutters
              sx={{
                mt: 1,
                border: 1,
                borderColor: 'divider',
                '&::before': { display: 'none' },
              }}
            >
              <AccordionSummary expandIcon={<span aria-hidden>▾</span>}>
                <Typography variant="subtitle2">Image preprocessing</Typography>
              </AccordionSummary>
              <AccordionDetails sx={{ pt: 0, display: 'flex', flexDirection: 'column' }}>
                <Typography variant="caption" color="text.secondary" sx={{ mb: 0.5 }}>
                  Applied to live camera frames in order: Denoise → CLAHE → Sharpen.
                </Typography>
                <FormControlLabel
                  control={
                    <Switch
                      checked={config.preprocessing?.denoise ?? false}
                      onChange={(_, checked) => onTogglePreprocessing('denoise', checked)}
                      disabled={isSaving}
                    />
                  }
                  label="Bilateral denoising"
                />
                <FormControlLabel
                  control={
                    <Switch
                      checked={config.preprocessing?.clahe ?? false}
                      onChange={(_, checked) => onTogglePreprocessing('clahe', checked)}
                      disabled={isSaving}
                    />
                  }
                  label="CLAHE contrast equalization"
                />
                <FormControlLabel
                  control={
                    <Switch
                      checked={config.preprocessing?.sharpen ?? false}
                      onChange={(_, checked) => onTogglePreprocessing('sharpen', checked)}
                      disabled={isSaving}
                    />
                  }
                  label="Unsharp mask sharpening"
                />
              </AccordionDetails>
            </Accordion>
          </>
        )}
      </Box>

      <Box sx={{ p: 2, borderTop: 1, borderColor: 'divider' }}>
        {isDirty && (
          <Typography variant="caption" color="warning.main" sx={{ display: 'block', mb: 1 }}>
            {canSave
              ? 'Name and source edits are not saved until you click Save.'
              : 'Fill in every sector and location name, and every camera source, before saving.'}
          </Typography>
        )}
        <Button
          variant="contained"
          fullWidth
          color={isDirty ? 'warning' : 'primary'}
          disabled={!canSave || !isDirty || isSaving || isLoading || isAnalyzing}
          onClick={onSave}
        >
          {isSaving ? 'Saving…' : isDirty ? 'Save unsaved changes' : 'Save configuration'}
        </Button>
      </Box>

      <Dialog
        open={confirmAnalyzeAll}
        onClose={() => setConfirmAnalyzeAll(false)}
      >
        <DialogTitle>Re-analyze all cameras?</DialogTitle>
        <DialogContent>
          <DialogContentText>
            This fetches a fresh frame and re-runs vision for {analyzableCount}{' '}
            {analyzableCount === 1 ? 'camera' : 'cameras'} with a source, including ones
            that already have metadata. It can take a while and uses Azure credits.
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setConfirmAnalyzeAll(false)}>Cancel</Button>
          <Button
            variant="contained"
            onClick={() => {
              setConfirmAnalyzeAll(false)
              onAnalyzeAll()
            }}
          >
            Re-analyze all
          </Button>
        </DialogActions>
      </Dialog>

      <Dialog
        open={previewCamera !== null && previewUrl !== null}
        onClose={() => setPreviewCamera(null)}
        maxWidth="md"
        fullWidth
      >
        <DialogTitle>{previewCamera?.name.trim() || 'Camera'}</DialogTitle>
        <DialogContent>
          {previewUrl && (
            <Box
              component="img"
              src={previewUrl}
              alt={previewCamera?.name.trim() || 'Camera preview'}
              sx={{ width: '100%', borderRadius: 1, display: 'block' }}
            />
          )}
          {previewCamera?.analysis?.description && (
            <Typography variant="body2" color="text.secondary" sx={{ mt: 1.5 }}>
              {previewCamera.analysis.description}
            </Typography>
          )}
        </DialogContent>
      </Dialog>
    </Box>
  )
}
