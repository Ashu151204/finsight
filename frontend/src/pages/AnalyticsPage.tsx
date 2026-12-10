import React, { useEffect, useMemo, useState } from 'react'
import {
  BarChart3,
  Calculator,
  Loader2,
  RefreshCw,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api/client'
import type { ComputedRatio, FinancialMetric } from '../types'

const COLORS = ['#38BDF8', '#14B8A6', '#818CF8', '#F59E0B', '#F472B6']

function toBillions(val: number | null | undefined, unit = 'million'): number | null {
  if (val === null || val === undefined || Number.isNaN(val)) return null
  if (unit === 'per_share') return val
  if (unit === 'billion') return Number(val.toFixed(2))
  if (unit === 'thousand') return Number((val / 1_000_000).toFixed(2))
  if (unit === 'million') return Number((val / 1000).toFixed(2))
  return Number((val / 1_000_000_000).toFixed(2))
}

function formatMoney(val: number | null | undefined, unit = 'million', currency = 'USD'): string {
  if (val === null || val === undefined || Number.isNaN(val)) return 'N/A'
  const sym = currency === 'USD' ? '$' : `${currency} `
  if (unit === 'per_share') return `${sym}${val.toFixed(2)}`
  const bil = toBillions(val, unit)
  if (bil === null) return 'N/A'
  return `${sym}${bil.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}B`
}

export const AnalyticsPage: React.FC = () => {
  const [metrics, setMetrics] = useState<FinancialMetric[]>([])
  const [ratios, setRatios] = useState<ComputedRatio[]>([])
  const [companies, setCompanies] = useState<string[]>([])
  const [years, setYears] = useState<string[]>([])
  const [selectedCompany, setSelectedCompany] = useState('')
  const [selectedYear, setSelectedYear] = useState('')
  const [loading, setLoading] = useState(true)
  const [extracting, setExtracting] = useState(false)
  const [notice, setNotice] = useState<string | null>(null)

  const fetchMetrics = async () => {
    try {
      setLoading(true)
      const res = await api.getAnalyticsMetrics({
        company: selectedCompany || undefined,
        financial_year: selectedYear || undefined,
      })
      setMetrics(res.metrics)
      setRatios(res.ratios)
      setCompanies(res.companies)
      setYears(res.financial_years)
    } catch (e) {
      setNotice(e instanceof Error ? e.message : 'Failed to load financial metrics')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchMetrics()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedCompany, selectedYear])

  const handleReExtract = async () => {
    try {
      setExtracting(true)
      setNotice(null)
      const res = await api.extractMetrics(undefined, true)
      setNotice(`Re-extracted metrics across ${res.processed_documents} indexed document(s).`)
      await fetchMetrics()
    } catch (e) {
      setNotice(e instanceof Error ? e.message : 'Extraction failed')
    } finally {
      setExtracting(false)
    }
  }

  // Build latest snapshot KPI cards when filtered to 1 company or aggregate latest
  const latestRow = useMemo(() => {
    const map: Record<string, { value: number | null; unit: string; currency: string; src: string }> =
      {}
    const ordered = [...metrics].sort((a, b) => a.financial_year.localeCompare(b.financial_year))
    for (const m of ordered) {
      map[m.metric_name] = {
        value: m.metric_value,
        unit: m.unit,
        currency: m.currency,
        src: `${m.company} FY${m.financial_year} (${m.document_name || m.document_id} p.${m.page_number})`,
      }
    }
    const rMap: Record<string, { value: number | null; unit: string }> = {}
    const orderedRatios = [...ratios].sort((a, b) =>
      a.financial_year.localeCompare(b.financial_year),
    )
    for (const r of orderedRatios) {
      rMap[r.ratio_name] = { value: r.value, unit: r.unit }
    }
    return { metrics: map, ratios: rMap }
  }, [metrics, ratios])

  // Pivot revenue & net income by year across companies for charts
  const yearlyChartData = useMemo(() => {
    const allYears = Array.from(new Set(metrics.map((m) => m.financial_year))).sort()
    const allComps = Array.from(new Set(metrics.map((m) => m.company))).sort()
    return {
      companies: allComps,
      revenueRows: allYears.map((yr) => {
        const row: Record<string, string | number | null> = { year: `FY${yr}` }
        for (const c of allComps) {
          const hit = metrics.find(
            (m) => m.company === c && m.financial_year === yr && m.metric_name === 'Revenue',
          )
          row[c] = hit ? toBillions(hit.metric_value, hit.unit) : null
        }
        return row
      }),
      equityPctRows: allYears.map((yr) => {
        const row: Record<string, string | number | null> = { year: `FY${yr}` }
        for (const c of allComps) {
          const hit = ratios.find(
            (r) =>
              r.company === c &&
              r.financial_year === yr &&
              r.ratio_name === "Shareholders' Equity %",
          )
          row[c] = hit?.value ?? null
        }
        return row
      }),
      opMarginRows: allYears.map((yr) => {
        const row: Record<string, string | number | null> = { year: `FY${yr}` }
        for (const c of allComps) {
          const hit = ratios.find(
            (r) =>
              r.company === c &&
              r.financial_year === yr &&
              r.ratio_name === 'Operating Margin',
          )
          row[c] = hit?.value ?? null
        }
        return row
      }),
      netMarginRows: allYears.map((yr) => {
        const row: Record<string, string | number | null> = { year: `FY${yr}` }
        for (const c of allComps) {
          const hit = ratios.find(
            (r) =>
              r.company === c &&
              r.financial_year === yr &&
              r.ratio_name === 'Net Profit Margin',
          )
          row[c] = hit?.value ?? null
        }
        return row
      }),
    }
  }, [metrics, ratios])

  // Latest year per company comparison chart
  const companyCompareBars = useMemo(() => {
    const allComps = Array.from(new Set(metrics.map((m) => m.company))).sort()
    return allComps.map((comp) => {
      const compMetrics = metrics
        .filter((m) => m.company === comp)
        .sort((a, b) => a.financial_year.localeCompare(b.financial_year))
      const latestYr = compMetrics[compMetrics.length - 1]?.financial_year
      const findBil = (name: string) => {
        const hit = compMetrics.find((m) => m.financial_year === latestYr && m.metric_name === name)
        return hit ? toBillions(hit.metric_value, hit.unit) : null
      }
      return {
        label: latestYr ? `${comp} (FY${latestYr})` : comp,
        Revenue: findBil('Revenue'),
        'Operating Income': findBil('Operating income'),
        'Net Income': findBil('Net income'),
      }
    })
  }, [metrics])

  const kpiCards = [
    {
      label: 'Revenue',
      val: latestRow.metrics['Revenue']
        ? formatMoney(
            latestRow.metrics['Revenue'].value,
            latestRow.metrics['Revenue'].unit,
            latestRow.metrics['Revenue'].currency,
          )
        : 'N/A',
      sub: latestRow.metrics['Revenue']?.src || 'Not extracted',
    },
    {
      label: 'Revenue Growth (YoY)',
      val:
        latestRow.ratios['Revenue Growth']?.value !== undefined &&
        latestRow.ratios['Revenue Growth']?.value !== null
          ? `${latestRow.ratios['Revenue Growth'].value.toFixed(2)}%`
          : 'N/A',
      sub: '((Curr - Prev) / Prev) × 100',
    },
    {
      label: 'Operating Income',
      val: latestRow.metrics['Operating income']
        ? formatMoney(
            latestRow.metrics['Operating income'].value,
            latestRow.metrics['Operating income'].unit,
          )
        : 'N/A',
      sub: latestRow.metrics['Operating income']?.src || 'Not extracted',
    },
    {
      label: 'Net Income',
      val: latestRow.metrics['Net income']
        ? formatMoney(
            latestRow.metrics['Net income'].value,
            latestRow.metrics['Net income'].unit,
          )
        : 'N/A',
      sub: latestRow.metrics['Net income']?.src || 'Not extracted',
    },
    {
      label: 'Operating Margin',
      val:
        latestRow.ratios['Operating Margin']?.value !== undefined &&
        latestRow.ratios['Operating Margin']?.value !== null
          ? `${latestRow.ratios['Operating Margin'].value.toFixed(2)}%`
          : 'N/A',
      sub: '(Operating Income / Revenue) × 100',
    },
    {
      label: 'Net Profit Margin',
      val:
        latestRow.ratios['Net Profit Margin']?.value !== undefined &&
        latestRow.ratios['Net Profit Margin']?.value !== null
          ? `${latestRow.ratios['Net Profit Margin'].value.toFixed(2)}%`
          : 'N/A',
      sub: '(Net Income / Revenue) × 100',
    },
    {
      label: 'Total Debt',
      val: latestRow.metrics['Total debt']
        ? formatMoney(
            latestRow.metrics['Total debt'].value,
            latestRow.metrics['Total debt'].unit,
          )
        : 'N/A',
      sub: latestRow.metrics['Total debt']?.src || 'Not extracted',
    },
    {
      label: "Shareholders' Equity (%)",
      val:
        latestRow.ratios["Shareholders' Equity %"]?.value !== undefined &&
        latestRow.ratios["Shareholders' Equity %"]?.value !== null
          ? `${latestRow.ratios["Shareholders' Equity %"].value.toFixed(2)}%`
          : 'N/A',
      sub: "(Shareholders' Equity / Total Assets) × 100",
    },
    {
      label: 'Debt-to-Equity Ratio',
      val:
        latestRow.ratios['Debt-to-Equity']?.value !== undefined &&
        latestRow.ratios['Debt-to-Equity']?.value !== null
          ? `${latestRow.ratios['Debt-to-Equity'].value.toFixed(3)}x`
          : 'N/A',
      sub: "Total Debt / Shareholders' Equity",
    },
  ]

  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div>
          <h2 className="text-xl font-semibold text-white">Structured Financial Analytics</h2>
          <p className="text-sm text-slate-400">
            Deterministically extracted line items & computed ratios with page-level source
            traceability. Missing figures are shown as N/A.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={selectedCompany}
            onChange={(e) => setSelectedCompany(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#0B1120] px-3 py-2 text-xs text-slate-200"
          >
            <option value="">All Companies</option>
            {companies.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>

          <select
            value={selectedYear}
            onChange={(e) => setSelectedYear(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#0B1120] px-3 py-2 text-xs text-slate-200"
          >
            <option value="">All Years</option>
            {years.map((y) => (
              <option key={y} value={y}>
                FY{y}
              </option>
            ))}
          </select>

          <button
            onClick={handleReExtract}
            disabled={extracting}
            className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/10 px-3 py-2 text-xs font-medium text-sky-300 hover:bg-sky-500/20 disabled:opacity-60"
          >
            {extracting ? (
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
            ) : (
              <RefreshCw className="h-3.5 w-3.5" />
            )}
            Re-extract Metrics
          </button>
        </div>
      </div>

      {notice && (
        <div className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-4 py-2.5 text-xs text-sky-200">
          {notice}
        </div>
      )}

      {loading && metrics.length === 0 ? (
        <div className="flex items-center gap-2 py-12 text-sm text-slate-400">
          <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
          Computing financial analytics...
        </div>
      ) : metrics.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
          No extracted financial metrics yet. Upload financial PDFs in the Document Library.
        </div>
      ) : (
        <>
          {/* 9 Financial KPI Cards */}
          <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3">
            {kpiCards.map((k) => (
              <div
                key={k.label}
                className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-4"
              >
                <div className="text-xs font-medium uppercase tracking-wider text-slate-400">
                  {k.label}
                </div>
                <div className="mt-2 text-2xl font-semibold text-white tabular-nums">{k.val}</div>
                <div className="mt-1 truncate text-[11px] text-slate-500" title={k.sub}>
                  {k.sub}
                </div>
              </div>
            ))}
          </div>

          {/* Charts Grid */}
          <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
            {/* Revenue Across Years */}
            <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                <BarChart3 className="h-4 w-4 text-sky-400" />
                Revenue Across Financial Years ($ Billions)
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={yearlyChartData.revenueRows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="year" stroke="#94A3B8" fontSize={12} />
                    <YAxis stroke="#94A3B8" fontSize={11} tickFormatter={(v) => `$${v}B`} />
                    <Tooltip
                      formatter={(val: number) => `$${Number(val).toFixed(2)}B`}
                      contentStyle={{
                        backgroundColor: '#0F172A',
                        borderColor: '#334155',
                        color: '#F8FAFC',
                        fontSize: '12px',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    {yearlyChartData.companies.map((c, idx) => (
                      <Bar
                        key={c}
                        dataKey={c}
                        fill={COLORS[idx % COLORS.length]}
                        radius={[4, 4, 0, 0]}
                      />
                    ))}
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Shareholders' Equity (%) Trends */}
            <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                <Calculator className="h-4 w-4 text-teal-400" />
                Shareholders&apos; Equity Trends (%)
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={yearlyChartData.equityPctRows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="year" stroke="#94A3B8" fontSize={12} />
                    <YAxis stroke="#94A3B8" fontSize={11} unit="%" />
                    <Tooltip
                      formatter={(val: number) => `${Number(val).toFixed(2)}%`}
                      contentStyle={{
                        backgroundColor: '#0F172A',
                        borderColor: '#334155',
                        color: '#F8FAFC',
                        fontSize: '12px',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    {yearlyChartData.companies.map((c, idx) => (
                      <Line
                        key={c}
                        type="monotone"
                        dataKey={c}
                        stroke={COLORS[idx % COLORS.length]}
                        strokeWidth={2.5}
                        dot={{ r: 4 }}
                        connectNulls
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Operating Margin Trends */}
            <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                <Calculator className="h-4 w-4 text-indigo-400" />
                Operating Margin Trends (%)
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={yearlyChartData.opMarginRows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="year" stroke="#94A3B8" fontSize={12} />
                    <YAxis stroke="#94A3B8" fontSize={11} unit="%" />
                    <Tooltip
                      formatter={(val: number) => `${Number(val).toFixed(2)}%`}
                      contentStyle={{
                        backgroundColor: '#0F172A',
                        borderColor: '#334155',
                        color: '#F8FAFC',
                        fontSize: '12px',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    {yearlyChartData.companies.map((c, idx) => (
                      <Line
                        key={c}
                        type="monotone"
                        dataKey={c}
                        stroke={COLORS[idx % COLORS.length]}
                        strokeWidth={2.5}
                        dot={{ r: 4 }}
                        connectNulls
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Net Income Margin Trends */}
            <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                <Calculator className="h-4 w-4 text-emerald-400" />
                Net Income Margin Trends (%)
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={yearlyChartData.netMarginRows}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="year" stroke="#94A3B8" fontSize={12} />
                    <YAxis stroke="#94A3B8" fontSize={11} unit="%" />
                    <Tooltip
                      formatter={(val: number) => `${Number(val).toFixed(2)}%`}
                      contentStyle={{
                        backgroundColor: '#0F172A',
                        borderColor: '#334155',
                        color: '#F8FAFC',
                        fontSize: '12px',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    {yearlyChartData.companies.map((c, idx) => (
                      <Line
                        key={c}
                        type="monotone"
                        dataKey={c}
                        stroke={COLORS[idx % COLORS.length]}
                        strokeWidth={2.5}
                        dot={{ r: 4 }}
                        connectNulls
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Company-wise Latest Financial Comparison */}
            <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5 xl:col-span-2">
              <div className="mb-3 flex items-center gap-2 text-sm font-semibold text-white">
                <BarChart3 className="h-4 w-4 text-amber-400" />
                Company-wise Latest Period Snapshot ($ Billions)
              </div>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={companyCompareBars}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="label" stroke="#94A3B8" fontSize={11} />
                    <YAxis stroke="#94A3B8" fontSize={11} tickFormatter={(v) => `$${v}B`} />
                    <Tooltip
                      formatter={(val: number) => `$${Number(val).toFixed(2)}B`}
                      contentStyle={{
                        backgroundColor: '#0F172A',
                        borderColor: '#334155',
                        color: '#F8FAFC',
                        fontSize: '12px',
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar dataKey="Revenue" fill="#38BDF8" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Operating Income" fill="#14B8A6" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Net Income" fill="#818CF8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* Deterministic Ratios Ledger */}
          <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
            <h3 className="mb-3 text-sm font-semibold text-white">
              Deterministic Financial Ratios (Python Formula Engine)
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 uppercase tracking-wider text-slate-500">
                    <th className="pb-2.5 font-medium">Company</th>
                    <th className="pb-2.5 font-medium">Year</th>
                    <th className="pb-2.5 font-medium">Ratio</th>
                    <th className="pb-2.5 font-medium text-right">Computed Value</th>
                    <th className="pb-2.5 font-medium">Formula</th>
                    <th className="pb-2.5 font-medium">Source Documents</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {ratios.map((r, i) => (
                    <tr key={i} className="text-slate-300">
                      <td className="py-2.5 font-medium text-white">{r.company}</td>
                      <td className="py-2.5 tabular-nums">FY{r.financial_year}</td>
                      <td className="py-2.5">{r.ratio_name}</td>
                      <td className="py-2.5 text-right font-semibold text-teal-300 tabular-nums">
                        {r.value !== null ? `${r.value}${r.unit}` : 'N/A'}
                      </td>
                      <td className="py-2.5 font-mono text-[11px] text-slate-400">{r.formula}</td>
                      <td className="py-2.5 text-slate-400">
                        {r.source_documents.join(', ')}
                        {r.warning && (
                          <span className="ml-2 text-amber-400">({r.warning})</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Extracted Source Metrics Ledger */}
          <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
            <h3 className="mb-3 text-sm font-semibold text-white">
              Extracted Metrics Audit Table ({metrics.length})
            </h3>
            <div className="max-h-96 overflow-auto">
              <table className="w-full text-left text-xs">
                <thead className="sticky top-0 bg-[#0B1120]">
                  <tr className="border-b border-slate-800 uppercase tracking-wider text-slate-500">
                    <th className="pb-2.5 font-medium">Company</th>
                    <th className="pb-2.5 font-medium">Period</th>
                    <th className="pb-2.5 font-medium">Metric</th>
                    <th className="pb-2.5 font-medium text-right">Value</th>
                    <th className="pb-2.5 font-medium">Unit</th>
                    <th className="pb-2.5 font-medium">Source Document</th>
                    <th className="pb-2.5 font-medium">Verbatim Line</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {metrics.map((m) => (
                    <tr key={m.metric_id} className="text-slate-300">
                      <td className="py-2.5 font-medium text-white">{m.company}</td>
                      <td className="py-2.5">{m.accounting_period}</td>
                      <td className="py-2.5">{m.metric_name}</td>
                      <td className="py-2.5 text-right font-mono text-sky-300 tabular-nums">
                        {formatMoney(m.metric_value, m.unit, m.currency)}
                      </td>
                      <td className="py-2.5 text-slate-400">
                        {m.unit === 'per_share' ? `${m.currency} (per_share)` : `${m.currency} (Billions)`}
                      </td>
                      <td className="py-2.5 text-slate-300">
                        {m.document_name || m.document_id} · p.{m.page_number}
                      </td>
                      <td
                        className="max-w-xs truncate py-2.5 text-slate-500"
                        title={m.source_text}
                      >
                        {m.source_text}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
