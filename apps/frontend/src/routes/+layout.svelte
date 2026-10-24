<script lang="ts">
	import './layout.css';
	import favicon from '#lib/assets/favicon.svg';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();
</script>

<svelte:head>
	<link rel="icon" href={favicon} />
</svelte:head>

<div class="min-h-screen bg-slate-50">
	<header class="border-b border-slate-200 bg-white">
		<div class="mx-auto max-w-6xl px-4 py-4">
			<h1 class="text-xl font-bold text-slate-800">Breast Cancer Detection</h1>
			<p class="text-sm text-slate-500">Upload mammograms to highlight potential risk areas</p>
		</div>
	</header>

	<main>
		{@render children()}
	</main>
</div>
