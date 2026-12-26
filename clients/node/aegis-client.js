'use strict';

/**
 * Zero-dependency Node.js client for Aegis Sec AI Hub.
 * Drop into any Node 20+ project (e.g. CitePulse, SaaS backends, CI scripts).
 */
class AegisClient {
  constructor({
    baseUrl = process.env.AEGIS_HUB_URL || 'http://127.0.0.1:8090',
    apiKey = process.env.AEGIS_API_KEY || '',
    timeoutMs = 60000
  } = {}) {
    this.baseUrl = String(baseUrl).replace(/\/+$/, '');
    this.apiKey = apiKey;
    this.timeoutMs = Number(timeoutMs) > 0 ? Number(timeoutMs) : 60000;
  }

  async _post(path, payload) {
    const headers = { 'Content-Type': 'application/json' };
    if (this.apiKey) headers['Authorization'] = `Bearer ${this.apiKey}`;
    const res = await fetch(`${this.baseUrl}${path}`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(this.timeoutMs)
    });
    if (!res.ok) {
      const text = await res.text().catch(() => '');
      throw new Error(`Aegis API HTTP ${res.status}: ${text}`);
    }
    return res.json();
  }

  async audit({ targetProject, artifactType = 'code', content }) {
    return this._post('/v1/agents/audit', {
      target_project: targetProject,
      artifact_type: artifactType,
      content
    });
  }

  async chat(messages, { temperature = 0.2, maxTokens = 1024 } = {}) {
    return this._post('/v1/chat/completions', {
      messages,
      temperature,
      max_tokens: maxTokens
    });
  }
}

module.exports = { AegisClient };
