<script lang="ts">
	import type { ImageResult } from '#lib/api.ts';

	interface Props {
		file: File;
		result: ImageResult;
	}

	let { file, result }: Props = $props();

	let src = $derived(URL.createObjectURL(file));

	$effect(() => {
		const url = src;
		return () => URL.revokeObjectURL(url);
	});
</script>

<article class="overflow-hidden rounded-xl border border-slate-200 bg-white shadow-sm">
	<div class="relative bg-black">
		<img {src} alt="Mammogram {result.filename}" class="block h-auto w-full" />
		{#each result.risk_areas as area, i (i)}
			<div
				class="absolute rounded-sm border-2 border-red-600 bg-red-500/40"
				style:left="{area.x * 100}%"
				style:top="{area.y * 100}%"
				style:width="{area.width * 100}%"
				style:height="{area.height * 100}%"
				title="Risk area"
			></div>
		{/each}
	</div>

	<div class="flex items-center justify-between gap-4 p-4">
		<span class="truncate text-sm text-slate-600" title={result.filename}>{result.filename}</span>
		<div class="shrink-0 text-right">
			<span
				class={[
					'rounded-full px-3 py-1 text-sm font-semibold',
					result.has_cancer ? 'bg-red-100 text-red-700' : 'bg-green-100 text-green-700'
				]}
			>
				{result.has_cancer ? 'Cancer detected' : 'No cancer detected'}
			</span>
			<p class="mt-1 text-xs text-slate-500">
				Confidence: {Math.round(result.confidence * 100)}%
			</p>
		</div>
	</div>
</article>
