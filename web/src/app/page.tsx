"use client";

import { useEffect, useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Badge } from "@/components/ui/badge";

type Agent = {
  name: string;
  run_status: string;
  llm_calls?: number;
  tool_calls?: number;
  steps?: number;
  git_branch?: string;
  git_changes?: number;
  patch_count?: number;
  skill_count?: number;
  service_running?: boolean;
};

type Dashboard = {
  agents: Agent[];
};

export default function Dashboard() {
  const [data, setData] = useState<Dashboard | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/dashboard")
      .then((r) => {
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        return r.json();
      })
      .then(setData)
      .catch((e) => setError(String(e)));
  }, []);

  const agents = data?.agents ?? [];

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-6">
      <div className="mx-auto max-w-7xl space-y-6">
        <header className="flex items-center justify-between">
          <div>
            <h1 className="text-3xl font-bold tracking-tight">Tali Control</h1>
            <p className="text-slate-400">Next.js + Tailwind + shadcn dashboard</p>
          </div>
          <Badge variant="secondary">Live</Badge>
        </header>

        {error && <Card><CardContent className="pt-6 text-red-400">{error}</CardContent></Card>}

        <div className="grid gap-4 md:grid-cols-3">
          <Card>
            <CardHeader><CardTitle>Agents</CardTitle></CardHeader>
            <CardContent className="text-3xl font-bold">{agents.length}</CardContent>
          </Card>
          <Card>
            <CardHeader><CardTitle>Learned Skills</CardTitle></CardHeader>
            <CardContent className="text-3xl font-bold">
              {agents.reduce((sum, a) => sum + (a.skill_count ?? 0), 0)}
            </CardContent>
          </Card>
          <Card>
            <CardHeader><CardTitle>Patch Proposals</CardTitle></CardHeader>
            <CardContent className="text-3xl font-bold">
              {agents.reduce((sum, a) => sum + (a.patch_count ?? 0), 0)}
            </CardContent>
          </Card>
        </div>

        <Card>
          <CardHeader><CardTitle>Agents</CardTitle></CardHeader>
          <CardContent>
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>Name</TableHead>
                  <TableHead>Status</TableHead>
                  <TableHead>LLM</TableHead>
                  <TableHead>Tools</TableHead>
                  <TableHead>Steps</TableHead>
                  <TableHead>Skills</TableHead>
                  <TableHead>Patches</TableHead>
                  <TableHead>Branch</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {agents.map((agent) => (
                  <TableRow key={agent.name}>
                    <TableCell className="font-medium">{agent.name}</TableCell>
                    <TableCell><Badge>{agent.run_status}</Badge></TableCell>
                    <TableCell>{agent.llm_calls ?? 0}</TableCell>
                    <TableCell>{agent.tool_calls ?? 0}</TableCell>
                    <TableCell>{agent.steps ?? 0}</TableCell>
                    <TableCell>{agent.skill_count ?? 0}</TableCell>
                    <TableCell>{agent.patch_count ?? 0}</TableCell>
                    <TableCell>{agent.git_branch ?? "-"}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </CardContent>
        </Card>
      </div>
    </main>
  );
}