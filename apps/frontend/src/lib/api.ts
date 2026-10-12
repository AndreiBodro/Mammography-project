import { PUBLIC_API_URL } from '$app/env/public';

/** Risk area with coordinates normalized to [0, 1] relative to the image size. */
export interface RiskArea {
	x: number;
	y: number;
	width: number;
	height: number;
}

export interface ImageResult {
	filename: string;
	has_cancer: boolean;
	confidence: number;
	risk_areas: RiskArea[];
}

export interface AnalyzeResponse {
	model_version: string;
	results: ImageResult[];
}

export const ACCEPTED_TYPES = ['image/png', 'image/jpeg'];

/** Sends the mammograms to the backend. Results are returned in the same order as `files`. */
export async function analyze(files: File[]): Promise<AnalyzeResponse> {
	const body = new FormData();
	for (const file of files) {
		body.append('files', file);
	}

	let response: Response;
	try {
		response = await fetch(`${PUBLIC_API_URL}/api/v1/analyze`, { method: 'POST', body });
	} catch {
		throw new Error(`Could not reach the analysis server at ${PUBLIC_API_URL}.`);
	}

	if (!response.ok) {
		const error = await response.json().catch(() => null);
		throw new Error(error?.detail ?? `Analysis failed (HTTP ${response.status}).`);
	}

	return response.json();
}
