import React, { useState } from 'react'
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  FileText,
  GitCompare,
  LayoutDashboard,
  Loader2,
  MessageSquareText,
  Shield,
  TrendingUp,
  X,
} from 'lucide-react'
import { api, getWorkspaceId, setWorkspaceId } from './api/client'
import { AnalyticsPage } from './pages/AnalyticsPage'
import { ComparisonPage } from './pages/ComparisonPage'
import { DashboardPage } from './pages/DashboardPage'
import { DocumentsPage } from './pages/DocumentsPage'
import { ResearchAssistantPage } from './pages/ResearchAssistantPage'

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'documents', label: 'Document Library', icon: FileText },
  { id: 'assistant', label: 'AI Research Chatbot', icon: MessageSquareText },
  { id: 'analytics', label: 'Financial Analytics', icon: BarChart3 },
  { id: 'comparison', label: 'Company Comparison', icon: GitCompare },
]

export function App() {
  const [activeTab, setActiveTab] = useState<string>('dashboard')
  const [workspaceInput, setWorkspaceInput] = useState<string>(getWorkspaceId())
  const [queuedPrompt, setQueuedPrompt] = useState<string | null>(null)
  const [activeUploads, setActiveUploads] = useState<string[]>([])
  const [uploadNotice, setUploadNotice] = useState<{ type: 'ok' | 'err'; text: string } | null>(null)
  const [uploadVersion, setUploadVersion] = useState<number>(0)

  const handleUploadFile = async (selectedFile: File) => {
    const fd = new FormData()
    fd.append('file', selectedFile)
    setActiveUploads((prev) => [...prev, selectedFile.name])
    setUploadNotice(null)
    try {
      const res = await api.uploadDocument(fd)
      setUploadNotice({ type: 'ok', text: res.message })
      setUploadVersion((v) => v + 1)
      return res
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Upload failed'
      setUploadNotice({ type: 'err', text: `${selectedFile.name}: ${msg}` })
      throw err
    } finally {
      setActiveUploads((prev) => {
        const idx = prev.indexOf(selectedFile.name)
        if (idx === -1) return prev
        const next = [...prev]
        next.splice(idx, 1)
        return next
      })
    }
  }

  const handleAskFromDashboard = (q: string) => {
    setQueuedPrompt(q)
    setActiveTab('assistant')
  }

  const handleWorkspaceChange = (e: React.FormEvent) => {
    e.preventDefault()
    setWorkspaceId(workspaceInput)
    window.location.reload()
  }

  return (
    <div className="flex min-h-screen bg-[#060A13] text-slate-100">
      {/* Left Navigation Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-800/80 bg-[#080D1A] lg:flex">
        <div className="flex items-center gap-2.5 border-b border-slate-800/80 px-5 py-4">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-sky-400 to-teal-400 text-slate-950">
            <TrendingUp className="h-4 w-4 stroke-[2.5]" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-tight text-white">FinSight</div>
            <div className="text-[10px] font-medium uppercase tracking-wider text-sky-400">
              Intelligence Copilot
            </div>
          </div>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon
            const active = activeTab === item.id
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition ${
                  active
                    ? 'border border-sky-500/30 bg-sky-500/10 text-sky-300'
                    : 'border border-transparent text-slate-400 hover:bg-slate-900 hover:text-slate-200'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {item.label}
              </button>
            )
          })}
        </nav>

        {/* Workspace Isolation Switcher */}
        <form onSubmit={handleWorkspaceChange} className="border-t border-slate-800/80 p-4">
          <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-slate-400">
            <Shield className="h-3.5 w-3.5 text-teal-400" />
            Isolated Workspace
          </div>
          <div className="flex gap-1.5">
            <input
              type="text"
              value={workspaceInput}
              onChange={(e) => setWorkspaceInput(e.target.value)}
              className="w-full rounded border border-slate-700 bg-[#060A13] px-2 py-1 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
            />
            <button
              type="submit"
              className="rounded bg-slate-800 px-2 py-1 text-[11px] font-medium text-slate-200 hover:bg-slate-700"
            >
              Set
            </button>
          </div>
        </form>
      </aside>

      {/* Main Content */}
      <div className="flex flex-1 flex-col">
        {/* Top Mobile Navigation Bar */}
        <header className="flex items-center justify-between border-b border-slate-800/80 bg-[#080D1A] px-4 py-3 lg:hidden">
          <div className="flex items-center gap-2">
            <TrendingUp className="h-5 w-5 text-sky-400" />
            <span className="font-bold text-white">FinSight</span>
          </div>
          <select
            value={activeTab}
            onChange={(e) => setActiveTab(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#060A13] px-3 py-1.5 text-xs text-white"
          >
            {NAV_ITEMS.map((i) => (
              <option key={i.id} value={i.id}>
                {i.label}
              </option>
            ))}
          </select>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 p-5 lg:p-7">
          {activeUploads.length > 0 && (
            <div className="mb-4 flex items-center gap-2.5 rounded-lg border border-sky-500/30 bg-sky-500/10 px-4 py-2.5 text-xs text-sky-200">
              <Loader2 className="h-4 w-4 shrink-0 animate-spin text-sky-400" />
              <span>
                Indexing <strong className="font-semibold text-white">{activeUploads.join(', ')}</strong> in the
                background — you can freely navigate to other pages while ingestion completes.
              </span>
            </div>
          )}

          {uploadNotice && activeTab !== 'documents' && (
            <div
              className={`mb-4 flex items-center justify-between gap-2.5 rounded-lg border px-4 py-2.5 text-xs ${
                uploadNotice.type === 'ok'
                  ? 'border-teal-500/30 bg-teal-500/10 text-teal-200'
                  : 'border-rose-500/30 bg-rose-500/10 text-rose-200'
              }`}
            >
              <div className="flex items-center gap-2">
                {uploadNotice.type === 'ok' ? (
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-teal-400" />
                ) : (
                  <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
                )}
                <span>{uploadNotice.text}</span>
              </div>
              <button
                onClick={() => setUploadNotice(null)}
                className="text-slate-400 hover:text-white"
                aria-label="Dismiss upload notice"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {activeTab === 'dashboard' && (
            <DashboardPage
              onNavigate={setActiveTab}
              onAskQuestion={handleAskFromDashboard}
            />
          )}
          {activeTab === 'documents' && (
            <DocumentsPage
              onUploadFile={handleUploadFile}
              isUploading={activeUploads.length > 0}
              uploadVersion={uploadVersion}
            />
          )}
          {activeTab === 'assistant' && (
            <ResearchAssistantPage
              initialPrompt={queuedPrompt}
              onClearInitialPrompt={() => setQueuedPrompt(null)}
            />
          )}
          {activeTab === 'analytics' && <AnalyticsPage />}
          {activeTab === 'comparison' && <ComparisonPage />}
        </main>
      </div>
    </div>
  )
}

export default App
