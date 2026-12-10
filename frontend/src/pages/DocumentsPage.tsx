import React, { useEffect, useState } from 'react'
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Loader2,
  RefreshCw,
  Trash2,
  Upload,
} from 'lucide-react'
import { api } from '../api/client'
import type { DocumentItem } from '../types'

interface DocumentsPageProps {
  onUploadFile: (file: File) => Promise<{ message: string }>
  isUploading: boolean
  uploadVersion: number
}

export const DocumentsPage: React.FC<DocumentsPageProps> = ({
  onUploadFile,
  isUploading,
  uploadVersion,
}) => {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [loading, setLoading] = useState(true)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [statusMsg, setStatusMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null)

  const [file, setFile] = useState<File | null>(null)

  const loadData = async (silent = false) => {
    try {
      if (!silent) setLoading(true)
      const docs = await api.listDocuments()
      setDocuments(docs)
    } catch (e) {
      setStatusMsg({ type: 'err', text: e instanceof Error ? e.message : 'Failed to load documents' })
    } finally {
      if (!silent) setLoading(false)
    }
  }

  useEffect(() => {
    loadData()
  }, [uploadVersion])

  useEffect(() => {
    const hasProcessing = documents.some((d) => d.processing_status === 'processing')
    if (!isUploading && !hasProcessing) return
    const timer = window.setInterval(() => {
      loadData(true)
    }, 3000)
    return () => window.clearInterval(timer)
  }, [isUploading, documents])

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!file) {
      setStatusMsg({ type: 'err', text: 'Select a PDF file to upload.' })
      return
    }
    const pickedFile = file
    setFile(null)
    const fileInput = document.getElementById('pdf-upload-input') as HTMLInputElement | null
    if (fileInput) fileInput.value = ''
    setStatusMsg({
      type: 'ok',
      text: `Started indexing '${pickedFile.name}'. You can browse other pages freely while it completes.`,
    })
    try {
      const res = await onUploadFile(pickedFile)
      setStatusMsg({ type: 'ok', text: res.message })
      await loadData(true)
    } catch (err) {
      setStatusMsg({ type: 'err', text: err instanceof Error ? err.message : 'Upload failed' })
      await loadData(true)
    }
  }

  const handleDelete = async (doc: DocumentItem) => {
    try {
      setDeletingId(doc.document_id)
      await api.deleteDocument(doc.document_id)
      setStatusMsg({
        type: 'ok',
        text: `Deleted '${doc.filename}' along with its chunks, Qdrant vectors, and extracted metrics.`,
      })
      await loadData()
    } catch (err) {
      setStatusMsg({ type: 'err', text: err instanceof Error ? err.message : 'Delete failed' })
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div>
          <h2 className="text-xl font-semibold text-white">Document Library & Ingestion</h2>
          <p className="text-sm text-slate-400">
            Upload PDF filings with page-aware chunking, BGE-small-en-v1.5 embeddings, and Qdrant
            indexing. Duplicate SHA-256 uploads are prevented automatically.
          </p>
        </div>
        <button
          onClick={() => loadData()}
          className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      {statusMsg && (
        <div
          className={`flex items-start gap-2.5 rounded-lg border px-4 py-3 text-sm ${
            statusMsg.type === 'ok'
              ? 'border-teal-500/30 bg-teal-500/10 text-teal-200'
              : 'border-rose-500/30 bg-rose-500/10 text-rose-200'
          }`}
        >
          {statusMsg.type === 'ok' ? (
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-teal-400" />
          ) : (
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          )}
          <span>{statusMsg.text}</span>
        </div>
      )}

      {/* Upload Form */}
      <form
        onSubmit={handleUpload}
        className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5"
      >
        <h3 className="mb-4 text-sm font-semibold text-white">Ingest New Financial PDF</h3>
        <div className="flex flex-col gap-4 sm:flex-row sm:items-end">
          <div className="flex-1">
            <label className="mb-1.5 block text-xs font-medium text-slate-400">
              PDF File (Company Name, Reporting Year & Report Type auto-detected from document)
            </label>
            <input
              id="pdf-upload-input"
              type="file"
              accept=".pdf,application/pdf"
              onChange={(e) => {
                const picked = e.target.files?.[0] || null
                setFile(picked)
              }}
              className="block w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-xs text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-sky-500/15 file:px-2.5 file:py-1 file:text-xs file:font-medium file:text-sky-300"
            />
          </div>

          <button
            type="submit"
            disabled={isUploading}
            className="inline-flex shrink-0 items-center gap-2 rounded-lg bg-sky-500 px-5 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:opacity-60"
          >
            {isUploading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Indexing in Background...
              </>
            ) : (
              <>
                <Upload className="h-4 w-4" />
                Upload & Index PDF
              </>
            )}
          </button>
        </div>

        <div className="mt-3 text-xs text-slate-500">
          Max 100 MB · Text-selectable PDFs only (scanned image PDFs are rejected explicitly)
        </div>
      </form>

      {/* Indexed Documents Table */}
      <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
        <div className="mb-4 flex items-center justify-between">
          <h3 className="text-sm font-semibold text-white">
            Indexed Documents ({documents.length})
          </h3>
        </div>
        {loading ? (
          <div className="flex items-center gap-2 py-8 text-sm text-slate-400">
            <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
            Loading document inventory...
          </div>
        ) : documents.length === 0 ? (
          <div className="rounded-lg border border-dashed border-slate-800 py-10 text-center text-sm text-slate-400">
            No documents indexed in this workspace yet.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-800 text-xs uppercase tracking-wider text-slate-500">
                  <th className="pb-3 font-medium">Document</th>
                  <th className="pb-3 font-medium">Company</th>
                  <th className="pb-3 font-medium">Year</th>
                  <th className="pb-3 font-medium">Type</th>
                  <th className="pb-3 font-medium text-right">Pages</th>
                  <th className="pb-3 font-medium text-right">Chunks</th>
                  <th className="pb-3 font-medium">Status</th>
                  <th className="pb-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {documents.map((doc) => (
                  <tr key={doc.document_id} className="hover:bg-slate-900/40">
                    <td className="py-3 pr-4">
                      <div className="flex items-center gap-2 font-medium text-slate-200">
                        <FileText className="h-4 w-4 shrink-0 text-sky-400" />
                        <span>{doc.filename}</span>
                      </div>
                    </td>
                    <td className="py-3 text-slate-300">{doc.company}</td>
                    <td className="py-3 tabular-nums text-slate-300">FY{doc.financial_year}</td>
                    <td className="py-3 text-xs text-slate-400">{doc.document_type}</td>
                    <td className="py-3 text-right tabular-nums text-slate-300">{doc.page_count}</td>
                    <td className="py-3 text-right tabular-nums text-slate-300">{doc.chunk_count}</td>
                    <td className="py-3">
                      <span
                        className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-medium ${
                          doc.processing_status === 'indexed'
                            ? 'bg-emerald-500/15 text-emerald-300'
                            : 'bg-amber-500/15 text-amber-300'
                        }`}
                      >
                        {doc.processing_status}
                      </span>
                    </td>
                    <td className="py-3 text-right">
                      <button
                        disabled={deletingId === doc.document_id}
                        onClick={() => handleDelete(doc)}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1 text-xs font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-50"
                      >
                        {deletingId === doc.document_id ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="h-3.5 w-3.5" />
                        )}
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
