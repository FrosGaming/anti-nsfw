import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import express from 'express';
import multer from 'multer';
import sharp from 'sharp';
import tf from '@tensorflow/tfjs-node';
import nsfwjs from 'nsfwjs';

const MODEL_JSON_PATH = path.join('model, 'model.json');

if (!fs.existsSync(MODEL_JSON_PATH)) {
	throw new Error(`Local model not found: ${MODEL_JSON_PATH}`);
}

const MODEL_URL = pathToFileURL(MODEL_JSON_PATH).href;

const ALLOWED_MIMES = new Set([
	'image/gif',
	'image/jpeg',
	'image/jpg',
	'image/png',
	'image/webp',
]);

const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB

const app = express();
const upload = multer({
	storage: multer.memoryStorage(),
	limits: { fileSize: MAX_FILE_SIZE },
	fileFilter: (_req, file, cb) => {
		if (ALLOWED_MIMES.has(file.mimetype.toLowerCase())) {
			cb(null, true);
		} else {
			cb(new Error('Unsupported format. Use GIF, JPEG, JPG, PNG, or WebP.'));
		}
	},
});

// Raw binary buffer (Content-Type: application/octet-stream atau image/*)
app.use(
	express.raw({
		type: ['application/octet-stream', ...ALLOWED_MIMES],
		limit: MAX_FILE_SIZE,
	})
);

// Opsional: base64 di JSON { "image": "..." }
app.use(express.json({ limit: '30mb' }));

// Load model lokal (fallback ke tf.io.fileSystem jika nsfwjs.load menolak file://)
let model;
try {
	model = await nsfwjs.load(MODEL_URL, { size: 299 });
} catch {
	const handler = tf.io.fileSystem(MODEL_JSON_PATH);
	model = await nsfwjs.load(handler, { size: 299 });
}

function predictionsToRating(predictions) {
	const rating = {};
	for (const p of predictions) {
		rating[p.className] = p.probability;
	}
	return rating;
}

function evaluateNsfw(rating) {
	const porn = rating.Porn ?? 0;
	const hentai = rating.Hentai ?? 0;
	const sexy = rating.Sexy ?? 0;
	const rate = porn + hentai + sexy;
	return porn > 0.4 || rate > 0.7;
}

async function classifyFrameBuffer(frameBuffer) {
	const normalizedPng = await sharp(frameBuffer, { animated: false })
		.removeAlpha()
		.resize(299, 299, { fit: 'cover' })
		.png()
		.toBuffer();

	const image = tf.node.decodeImage(normalizedPng, 3);
	try {
		const predictions = await model.classify(image);
		return predictionsToRating(predictions);
	} finally {
		image.dispose();
	}
}

async function classifyBuffer(buffer) {
	const meta = await sharp(buffer, { animated: true }).metadata();
	const format = (meta.format || '').toLowerCase();

	if (!['gif', 'jpeg', 'jpg', 'png', 'webp'].includes(format)) {
		throw new Error('Unsupported image format.');
	}

	// GIF animasi: ambil sampel maksimal 8 frame lalu rata-ratakan
	if (format === 'gif' && (meta.pages ?? 1) > 1) {
		const totalPages = meta.pages;
		const sampleCount = Math.min(totalPages, 8);
		const frameRatings = [];

		for (let i = 0; i < sampleCount; i++) {
			const page = Math.floor((i * totalPages) / sampleCount);
			const frameBuffer = await sharp(buffer, { page, animated: false })
				.png()
				.toBuffer();
			frameRatings.push(await classifyFrameBuffer(frameBuffer));
		}

		const avg = {};
		const keys = Object.keys(frameRatings[0] || {});
		for (const k of keys) {
			avg[k] =
				frameRatings.reduce((sum, r) => sum + (r[k] ?? 0), 0) /
				frameRatings.length;
		}

		return { rating: avg, framesChecked: frameRatings.length, format };
	}

	const rating = await classifyFrameBuffer(buffer);
	return { rating, framesChecked: 1, format };
}

function extractInputBuffer(req) {
	if (req.file?.buffer) {
		return req.file.buffer;
	}
	if (Buffer.isBuffer(req.body) && req.body.length > 0) {
		return req.body;
	}
	if (typeof req.body?.image === 'string') {
		const cleaned = req.body.image.replace(/^data:image\/\w+;base64,/, '');
		return Buffer.from(cleaned, 'base64');
	}
	return null;
}

app.post('/', upload.single('image'), async (req, res) => {
	const buffer = extractInputBuffer(req);
	if (!buffer || buffer.length === 0) {
		return res.status(400).json({
			status: 400,
			message:
				'Image buffer is required (multipart field "image", raw buffer, or base64 "image").',
		});
	}

	try {
		const { rating, framesChecked, format } = await classifyBuffer(buffer);
		const isNsfw = evaluateNsfw(rating);

		return res.status(200).json({
			status: 200,
			format,
			framesChecked,
			...rating,
			isNsfw,
		});
	} catch (err) {
		return res.status(400).json({
			status: 400,
			message: err?.message || 'Error occurred while processing the image.',
		});
	}
});

app.use((err, _req, res, _next) => {
	const status = err?.code === 'LIMIT_FILE_SIZE' ? 413 : 400;
	res.status(status).json({
		status,
		message: err?.message || 'Invalid upload.',
	});
});

const port = process.env.PORT || process.env.SERVER_PORT || 3000;
app.listen(port, () => {
	console.log(`Server is ready. listening on http://localhost:${port} .`);
	console.log(`Local model: ${MODEL_JSON_PATH}`);
});
