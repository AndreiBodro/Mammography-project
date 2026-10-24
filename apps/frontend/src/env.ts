import { defineEnvVars } from '@sveltejs/kit/env';

export const variables = defineEnvVars({
	PUBLIC_API_URL: {
		public: true,
		description: 'Base URL of the FastAPI backend, as seen from the browser.',
		schema: (value) => value || 'http://localhost:8000'
	}
});
