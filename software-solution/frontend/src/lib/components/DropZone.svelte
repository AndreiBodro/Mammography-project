<script lang="ts">
	import { ACCEPTED_TYPES } from '#lib/api.ts';

	interface Props {
		onfiles: (files: File[]) => void;
		disabled?: boolean;
	}

	let { onfiles, disabled = false }: Props = $props();

	let dragging = $state(false);
	let rejected = $state<string[]>([]);

	function handle(list: FileList | null | undefined) {
		if (!list || disabled) return;

		const files = Array.from(list);
		const accepted = files.filter((file) => ACCEPTED_TYPES.includes(file.type));
		rejected = files.filter((file) => !ACCEPTED_TYPES.includes(file.type)).map((file) => file.name);

		if (accepted.length > 0) onfiles(accepted);
	}
</script>

<label
	class={[
		'flex cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border-2 border-dashed p-12 text-center transition-colors',
		dragging ? 'border-blue-500 bg-blue-50' : 'border-slate-300 bg-white hover:border-slate-400',
		disabled && 'pointer-events-none opacity-50'
	]}
	ondragenter={(event) => {
		event.preventDefault();
		dragging = true;
	}}
	ondragover={(event) => event.preventDefault()}
	ondragleave={(event) => {
		// Ignore dragleave events fired when moving over child elements.
		if (!event.currentTarget.contains(event.relatedTarget as Node | null)) dragging = false;
	}}
	ondrop={(event) => {
		event.preventDefault();
		dragging = false;
		handle(event.dataTransfer?.files);
	}}
>
	<span class="text-lg font-medium text-slate-700">Drag & drop mammograms here</span>
	<span class="text-sm text-slate-500"
		>or click to browse — PNG or JPEG, multiple files allowed</span
	>
	<input
		type="file"
		class="sr-only"
		multiple
		accept={ACCEPTED_TYPES.join(',')}
		{disabled}
		onchange={(event) => {
			handle(event.currentTarget.files);
			// Allow selecting the same files again.
			event.currentTarget.value = '';
		}}
	/>
</label>

{#if rejected.length > 0}
	<p class="mt-2 text-sm text-red-600">
		Skipped unsupported files (only PNG and JPEG are accepted): {rejected.join(', ')}
	</p>
{/if}
