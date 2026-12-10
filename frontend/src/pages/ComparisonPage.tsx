import React, { useEffect, useState } from 'react'
import { AlertTriangle, ArrowLeftRight, Loader2 } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api/client'
import type { CompareResponse } from '../types'

function toBillions(val: number | null | undefined, unit = 'million'): number | null {
  if (val === null || val === undefined || Number.isNaN(val)) return null
  if (unit === 'billion') return Number(val.toFixed(2))
  if (unit === 'thousand') return Number((val / 1_000_000).toFixed(2))
  if (unit === 'million') return Number((val / 1000).toFixed(2))
  return Number((val / 1_000_000_000).toFixed(2))
}

function fmtBillions(val: number | null | undefined, unit = 'million', currency = 'USD'): string {
  const bil = toBillions(val, unit)
  if (bil === null) return 'N/A'
  const sym = currency === 'USD' ? '$' : `${currency} `
  return `${sym}${bil.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}B`
}

function fmtVal(val: number | null | undefined, suffix = ''): string {
  if (val === null || val === undefined || Number.isNaN(val)) return 'N/A'
  return `${val.toLocaleString(undefined, { maximumFractionDigits: 2 })}${suffix}`
}

export const ComparisonPage: React.FC = () => {
  const [companies, setCompanies] = useState<string[]>([])
  const [years, setYears] = useState<string[]>([])
  const [companyA, setCompanyA] = useState('')
  const [companyB, setCompanyB] = useState('')
  const [yearA, setYearA] = useState('')
  const [yearB, setYearB] = useState('')
  const [comparison, setComparison] = useState<CompareResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api
      .getAnalyticsMetrics()
      .then((res) => {
        setCompanies(res.companies)
        setYears(res.financial_years)
        if (res.companies.length >= 2) {
          setCompanyA(res.companies[0])
          setCompanyB(res.companies[1])
        } else if (res.companies.length === 1) {
          setCompanyA(res.companies[0])
          setCompanyB(res.companies[0])
        }
      })
      .catch(() => {})
  }, [])

  const runCompare = async () => {
    if (!companyA || !companyB) return
    try {
      setLoading(true)
      setError(null)
      const res = await api.compareCompanies({
        company_a: companyA,
        company_b: companyB,
        financial_year_a: yearA || null,
        financial_year_b: yearB || null,
      })
      setComparison(res)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Comparison failed')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (companyA && companyB) {
      runCompare()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [companyA, companyB, yearA, yearB])

  const scaleChartData = comparison
    ? [
        {
          metric: 'Revenue ($B)',
          [comparison.company_a.company]: toBillions(
            comparison.company_a.metrics['Revenue'],
            comparison.company_a.unit || 'million',
          ),
          [comparison.company_b.company]: toBillions(
            comparison.company_b.metrics['Revenue'],
            comparison.company_b.unit || 'million',
          ),
        },
        {
          metric: 'Operating Income ($B)',
          [comparison.company_a.company]: toBillions(
            comparison.company_a.metrics['Operating income'],
            comparison.company_a.unit || 'million',
          ),
          [comparison.company_b.company]: toBillions(
            comparison.company_b.metrics['Operating income'],
            comparison.company_b.unit || 'million',
          ),
        },
        {
          metric: 'Net Income ($B)',
          [comparison.company_a.company]: toBillions(
            comparison.company_a.metrics['Net income'],
            comparison.company_a.unit || 'million',
          ),
          [comparison.company_b.company]: toBillions(
            comparison.company_b.metrics['Net income'],
            comparison.company_b.unit || 'million',
          ),
        },
      ]
    : []

  const ratioChartData = comparison
    ? [
        {
          metric: 'Revenue Growth (%)',
          [comparison.company_a.company]: comparison.company_a.ratios['Revenue Growth'],
          [comparison.company_b.company]: comparison.company_b.ratios['Revenue Growth'],
        },
        {
          metric: 'Operating Margin (%)',
          [comparison.company_a.company]: comparison.company_a.ratios['Operating Margin'],
          [comparison.company_b.company]: comparison.company_b.ratios['Operating Margin'],
        },
        {
          metric: 'Net Income Margin (%)',
          [comparison.company_a.company]: comparison.company_a.ratios['Net Profit Margin'],
          [comparison.company_b.company]: comparison.company_b.ratios['Net Profit Margin'],
        },
      ]
    : []

  const rows = comparison
    ? [
        {
          label: 'Revenue ($B)',
          a: fmtBillions(
            comparison.company_a.metrics['Revenue'],
            comparison.company_a.unit || 'million',
            comparison.company_a.currency || 'USD',
          ),
          b: fmtBillions(
            comparison.company_b.metrics['Revenue'],
            comparison.company_b.unit || 'million',
            comparison.company_b.currency || 'USD',
          ),
        },
        {
          label: 'Revenue Growth (YoY)',
          a: fmtVal(comparison.company_a.ratios['Revenue Growth'], '%'),
          b: fmtVal(comparison.company_b.ratios['Revenue Growth'], '%'),
        },
        {
          label: 'Operating Income ($B)',
          a: fmtBillions(
            comparison.company_a.metrics['Operating income'],
            comparison.company_a.unit || 'million',
            comparison.company_a.currency || 'USD',
          ),
          b: fmtBillions(
            comparison.company_b.metrics['Operating income'],
            comparison.company_b.unit || 'million',
            comparison.company_b.currency || 'USD',
          ),
        },
        {
          label: 'Net Income ($B)',
          a: fmtBillions(
            comparison.company_a.metrics['Net income'],
            comparison.company_a.unit || 'million',
            comparison.company_a.currency || 'USD',
          ),
          b: fmtBillions(
            comparison.company_b.metrics['Net income'],
            comparison.company_b.unit || 'million',
            comparison.company_b.currency || 'USD',
          ),
        },
        {
          label: 'Operating Margin (%)',
          a: fmtVal(comparison.company_a.ratios['Operating Margin'], '%'),
          b: fmtVal(comparison.company_b.ratios['Operating Margin'], '%'),
        },
        {
          label: 'Net Income Margin (%)',
          a: fmtVal(comparison.company_a.ratios['Net Profit Margin'], '%'),
          b: fmtVal(comparison.company_b.ratios['Net Profit Margin'], '%'),
        },
        {
          label: 'Debt-to-Equity Ratio',
          a: fmtVal(comparison.company_a.ratios['Debt-to-Equity'], 'x'),
          b: fmtVal(comparison.company_b.ratios['Debt-to-Equity'], 'x'),
        },
      ]
    : []

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-xl font-semibold text-white">Side-by-Side Company Comparison</h2>
        <p className="text-sm text-slate-400">
          Compare financial scale, profitability, growth, and leverage across indexed companies.
          Incompatible periods or accounting definitions trigger explicit warnings.
        </p>
      </div>

      {/* Selector Bar */}
      <div className="grid grid-cols-1 gap-4 rounded-xl border border-slate-800/80 bg-[#0B1120] p-5 md:grid-cols-5">
        <div>
          <label className="mb-1 block text-xs text-slate-400">Company A</label>
          <select
            value={companyA}
            onChange={(e) => setCompanyA(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white"
          >
            <option value="">Select company...</option>
            {companies.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1 block text-xs text-slate-400">Year A (optional)</label>
          <select
            value={yearA}
            onChange={(e) => setYearA(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white"
          >
            <option value="">Latest Available</option>
            {years.map((y) => (
              <option key={y} value={y}>
                FY{y}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-end justify-center pb-2">
          <ArrowLeftRight className="h-5 w-5 text-sky-400" />
        </div>

        <div>
          <label className="mb-1 block text-xs text-slate-400">Company B</label>
          <select
            value={companyB}
            onChange={(e) => setCompanyB(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white"
          >
            <option value="">Select company...</option>
            {companies.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1 block text-xs text-slate-400">Year B (optional)</label>
          <select
            value={yearB}
            onChange={(e) => setYearB(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#070B14] px-3 py-2 text-sm text-white"
          >
            <option value="">Latest Available</option>
            {years.map((y) => (
              <option key={y} value={y}>
                FY{y}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      {comparison && comparison.warnings.length > 0 && (
        <div className="space-y-1.5 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-xs text-amber-200">
          <div className="flex items-center gap-2 font-semibold text-amber-300">
            <AlertTriangle className="h-4 w-4" />
            Comparability Notices
          </div>
          <ul className="list-disc space-y-1 pl-5">
            {comparison.warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {loading ? (
        <div className="flex items-center gap-2 py-10 text-sm text-slate-400">
          <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
          Building financial comparison...
        </div>
      ) : !comparison ? (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
          Index at least one company's reports to run a comparison.
        </div>
      ) : (
        <>
          {/* Comparison Table */}
          <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-800 text-xs uppercase tracking-wider text-slate-500">
                    <th className="pb-3 font-medium">Metric / Ratio</th>
                    <th className="pb-3 font-medium text-right text-sky-300">
                      {comparison.company_a.company} (FY{comparison.company_a.financial_year || '—'})
                    </th>
                    <th className="pb-3 font-medium text-right text-teal-300">
                      {comparison.company_b.company} (FY{comparison.company_b.financial_year || '—'})
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {rows.map((r) => (
                    <tr key={r.label}>
                      <td className="py-3 font-medium text-slate-200">{r.label}</td>
                      <td className="py-3 text-right font-mono text-sky-200 tabular-nums">{r.a}</td>
                      <td className="py-3 text-right font-mono text-teal-200 tabular-nums">{r.b}</td>
                    </tr>
                  ))}
                  <tr className="text-xs text-slate-400">
                    <td className="py-3">Accounting Period & Source</td>
                    <td className="py-3 text-right">
                      {comparison.company_a.accounting_period || 'N/A'} ·{' '}
                      {comparison.company_a.source_documents.join(', ') || 'None'}
                    </td>
                    <td className="py-3 text-right">
                      {comparison.company_b.accounting_period || 'N/A'} ·{' '}
                      {comparison.company_b.source_documents.join(', ') || 'None'}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          {/* Comparison Charts */}
          <div className="grid grid-cols-1 gap-5 xl:grid-cols-2">
            <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
              <h3 className="mb-3 text-sm font-semibold text-white">
                Revenue & Profitability Scale ($ Billions)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={scaleChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="metric" stroke="#94A3B8" fontSize={11} />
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
                    <Bar
                      dataKey={comparison.company_a.company}
                      fill="#38BDF8"
                      radius={[4, 4, 0, 0]}
                    />
                    <Bar
                      dataKey={comparison.company_b.company}
                      fill="#14B8A6"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-xl border border-slate-800/80 bg-[#0B1120] p-5">
              <h3 className="mb-3 text-sm font-semibold text-white">
                Growth & Margin Comparison (%)
              </h3>
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={ratioChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                    <XAxis dataKey="metric" stroke="#94A3B8" fontSize={11} />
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
                    <Bar
                      dataKey={comparison.company_a.company}
                      fill="#38BDF8"
                      radius={[4, 4, 0, 0]}
                    />
                    <Bar
                      dataKey={comparison.company_b.company}
                      fill="#14B8A6"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  )
}
